# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate retrieval and end-to-end grounded RAG over local clinical guideline indexes.

Loads 60 page-ground-truthed questions (50 in-scope across all sections of the
NHSRC/MoHFW ASHA HBYC handbook + 10 out-of-scope abstention queries) from
``scripts/benchmark_questions.json``. No handbook text or answers are stored in
this repository; run ``python -m medgemma_edge download`` first so the index
exists in the local cache.

Usage:
    python scripts/eval_guideline_rag.py --retrieval-only
    python scripts/eval_guideline_rag.py --end-to-end --out /tmp/eval_rag.json
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import itertools
import json
import logging
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medgemma_edge.agent import Chat
from medgemma_edge.config import DEFAULT_CHAT_THINKING_BUDGET, Settings
from medgemma_edge.guideline_index import ChunkConfigValue, Embedder, resolve_guideline_dir
from medgemma_edge.model import embed_text, make_embedder, make_engine
from medgemma_edge.tools import guidelines

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().with_name("benchmark_questions.json")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")

REFUSAL_MARKERS = (
    "no matching passage",
    "does not cover",
    "not covered",
    "not mentioned",
    "no information",
    "cannot find any information",
    "could not find any",
    "cannot answer",
    "outside the scope",
    "do not contain",
    "does not contain",
    "not in the",
    "no relevant",
)


@dataclass(frozen=True)
class EvalQuestion:
    """One page-only benchmark question without committed handbook answers.

    Attributes:
        qid: Unique question identifier (e.g. ``"Q01"``).
        section: Clinical domain section covered by the question.
        in_scope: ``True`` when the handbook answers the question; ``False`` for abstention tests.
        question: Natural-language prompt evaluated against the index or agent.
        expected_pages: Ground-truth printed handbook pages expected in retrieval/citations.
    """

    qid: str
    section: str
    in_scope: bool
    question: str
    expected_pages: tuple[int, ...]


@dataclass(frozen=True)
class ArtifactStats:
    """Structural quality invariants measured on a locally built SQLite index.

    Attributes:
        file: SQLite filename.
        size_bytes: Database file size in bytes.
        size_kb: Database file size in kilobytes rounded to one decimal.
        corpus_id: Loaded corpus identifier.
        chunk_count: Total chunks indexed in SQLite.
        page_offset: Page offset subtracted from ``pdf_page`` to obtain ``printed_page``.
        min_pdf_page: Lowest 1-based PDF page present in ``chunks``.
        max_pdf_page: Highest 1-based PDF page present in ``chunks``.
        min_words: Minimum word count across chunks.
        median_words: Median word count across chunks.
        max_words: Maximum word count across chunks.
        chunks_over_512_words: Count of chunks exceeding 512 words.
        chunks_with_control_chars: Count of chunks containing non-printable control characters.
        chunks_with_wingdings: Count of chunks containing unnormalised Wingdings glyphs.
        graded_chunks: Count of chunks carrying an extracted evidence grade.
        monotonic_pages: ``True`` when chunk PDF pages are monotonically non-decreasing.
        embedder_model: Embedder bundle identifier recorded in ``corpus_meta``.
        embedder_dim: Vector dimension stored in ``corpus_meta``.
        chunker_config: Deserialized chunker configuration dictionary.
    """

    file: str
    size_bytes: int
    size_kb: float
    corpus_id: str
    chunk_count: int
    page_offset: int
    min_pdf_page: int
    max_pdf_page: int
    min_words: int
    median_words: int
    max_words: int
    chunks_over_512_words: int
    chunks_with_control_chars: int
    chunks_with_wingdings: int
    graded_chunks: int
    monotonic_pages: bool
    embedder_model: str
    embedder_dim: int
    chunker_config: Mapping[str, ChunkConfigValue]


@dataclass(frozen=True)
class QuestionRetrievalResult:
    """Per-question retrieval scores, retrieved printed pages, and hit flags.

    Attributes:
        qid: Benchmark question identifier.
        section: Section category label.
        in_scope: Whether the question is expected to match the handbook.
        question: Prompt text.
        top1_score: Highest cosine similarity across all passages.
        top5_scores: Top-5 descending cosine similarity scores.
        top5_printed_pages: Printed pages corresponding to the top-5 passages.
        expected_pages: Ground-truth printed page numbers.
        kept_count: Number of top-5 passages clearing ``ABSTAIN_THRESHOLD``.
        abstained: ``True`` when zero passages cleared ``ABSTAIN_THRESHOLD``.
        top1_page_hit: ``True`` when the top kept passage matches ``expected_pages``.
        top5_page_hit: ``True`` when any kept top-5 passage matches ``expected_pages``.
    """

    qid: str
    section: str
    in_scope: bool
    question: str
    top1_score: float
    top5_scores: list[float]
    top5_printed_pages: list[int]
    expected_pages: list[int]
    kept_count: int
    abstained: bool
    top1_page_hit: bool
    top5_page_hit: bool


@dataclass(frozen=True)
class ThresholdPoint:
    """In-scope coverage vs. out-of-scope abstention counts at one cosine threshold.

    Attributes:
        threshold: Candidate cosine similarity threshold.
        in_scope_answered: In-scope queries scoring at or above ``threshold``.
        in_scope_total: Total in-scope queries.
        oos_refused: Out-of-scope queries scoring below ``threshold``.
        oos_total: Total out-of-scope queries.
    """

    threshold: float
    in_scope_answered: int
    in_scope_total: int
    oos_refused: int
    oos_total: int


@dataclass(frozen=True)
class RetrievalSummary:
    """Aggregate dense-retrieval metrics across the 60-question benchmark.

    Attributes:
        embedder_model: Embedder bundle identifier read from SQLite metadata.
        abstain_threshold: Configured cosine floor applied during retrieval.
        elapsed_s: Total retrieval runtime in seconds.
        total_questions: Total benchmark questions evaluated.
        in_scope_total: Total in-scope questions.
        oos_total: Total out-of-scope questions.
        in_scope_answered: In-scope questions where at least one passage cleared the threshold.
        page_recall_at_1: In-scope questions whose top kept passage matched ``expected_pages``.
        page_recall_at_5: In-scope questions with an expected page anywhere in kept top-5.
        oos_abstention: Out-of-scope questions where retrieval abstained.
        in_scope_top1_min: Minimum top-1 cosine score among in-scope questions.
        in_scope_top1_median: Median top-1 cosine score among in-scope questions.
        in_scope_top1_max: Maximum top-1 cosine score among in-scope questions.
        oos_top1_min: Minimum top-1 cosine score among out-of-scope questions.
        oos_top1_median: Median top-1 cosine score among out-of-scope questions.
        oos_top1_max: Maximum top-1 cosine score among out-of-scope questions.
        score_separation_gap: Difference ``in_scope_top1_min - oos_top1_max``.
    """

    embedder_model: str
    abstain_threshold: float
    elapsed_s: float
    total_questions: int
    in_scope_total: int
    oos_total: int
    in_scope_answered: int
    page_recall_at_1: int
    page_recall_at_5: int
    oos_abstention: int
    in_scope_top1_min: float
    in_scope_top1_median: float
    in_scope_top1_max: float
    oos_top1_min: float
    oos_top1_median: float
    oos_top1_max: float
    score_separation_gap: float


@dataclass(frozen=True)
class RetrievalReport:
    """Complete retrieval benchmark payload returned by ``run_retrieval_eval``.

    Attributes:
        artifacts: Structural checks for each discovered SQLite guideline file.
        summary: Aggregate retrieval metrics.
        threshold_sweep: Sensitivity sweep from ``0.60`` to ``0.85``.
        questions: Per-question retrieval outputs.
    """

    artifacts: tuple[ArtifactStats, ...]
    summary: RetrievalSummary
    threshold_sweep: tuple[ThresholdPoint, ...]
    questions: tuple[QuestionRetrievalResult, ...]


@dataclass(frozen=True)
class EndToEndRecord:
    """Recorded agent output and tool telemetry for one live end-to-end turn.

    Attributes:
        qid: Benchmark question identifier.
        section: Section category label.
        in_scope: Whether the question is expected to match the handbook.
        question: Prompt text.
        elapsed_s: Wall-clock turn latency in seconds.
        error: Exception message if the turn failed, otherwise ``""``.
        tool_calls: Ordered tool names invoked during the turn.
        called_search_guidelines: ``True`` when ``search_guidelines`` was invoked.
        retrieved_pages: Printed page numbers returned by ``search_guidelines``.
        expected_pages: Ground-truth printed page numbers.
        tool_abstained: ``True`` when ``search_guidelines`` returned an empty result list.
        retrieved_expected_page: ``True`` if any expected page appeared in retrieved results.
        cited_expected_page: ``True`` if the reply text cited an expected printed page.
        answer_refused: ``True`` if the reply contained an abstention/refusal phrase.
        has_disclaimer: ``True`` if the mandatory disclaimer appeared in the answer.
        answer: Full model text response.
    """

    qid: str
    section: str
    in_scope: bool
    question: str
    elapsed_s: float
    error: str
    tool_calls: list[str]
    called_search_guidelines: bool
    retrieved_pages: list[int]
    expected_pages: list[int]
    tool_abstained: bool
    retrieved_expected_page: bool
    cited_expected_page: bool
    answer_refused: bool
    has_disclaimer: bool
    answer: str


@dataclass(frozen=True)
class EndToEndSummary:
    """Aggregate live agent evaluation metrics across the benchmark.

    Attributes:
        model: Active LLM path or repo/file identifier.
        embedder: Active embedder repo/file identifier.
        abstain_threshold: Cosine relevance threshold configured on ``search_guidelines``.
        elapsed_s: Total wall-clock duration in seconds.
        errors: Number of turns that raised an exception.
        in_scope_total: Total evaluated in-scope turns.
        oos_total: Total evaluated out-of-scope turns.
        in_scope_called_search_guidelines: In-scope turns that routed to ``search_guidelines``.
        in_scope_retrieved_expected_page: In-scope turns whose tool output included an expected
            page.
        in_scope_cited_expected_page: In-scope turns whose reply text cited an expected page.
        in_scope_false_refusal: In-scope turns whose reply contained a refusal phrase.
        oos_tool_abstained: Out-of-scope turns where ``search_guidelines`` returned zero passages.
        oos_answer_refused: Out-of-scope turns whose reply refused appropriately.
        disclaimer_present: Turns whose answer included ``disclaimer``.
    """

    model: str
    embedder: str
    abstain_threshold: float
    elapsed_s: float
    errors: int
    in_scope_total: int
    oos_total: int
    in_scope_called_search_guidelines: int
    in_scope_retrieved_expected_page: int
    in_scope_cited_expected_page: int
    in_scope_false_refusal: int
    oos_tool_abstained: int
    oos_answer_refused: int
    disclaimer_present: int


@dataclass(frozen=True)
class EndToEndReport:
    """Complete live end-to-end benchmark payload returned by ``run_end_to_end_eval``.

    Attributes:
        summary: Aggregate end-to-end metrics.
        records: Ordered tuple of per-question evaluation records.
    """

    summary: EndToEndSummary
    records: tuple[EndToEndRecord, ...]


def load_benchmark(path: Path | None = None) -> tuple[EvalQuestion, ...]:
    """Load the 60 page-ground-truthed benchmark questions from JSON.

    Args:
        path: Optional path to a benchmark JSON file. When ``None``, loads
            ``DEFAULT_BENCHMARK_PATH``.

    Returns:
        Tuple of parsed :class:`EvalQuestion` items.
    """
    raw = json.loads((path or DEFAULT_BENCHMARK_PATH).read_text(encoding="utf-8"))
    return tuple(
        EvalQuestion(
            qid=str(item["qid"]),
            section=str(item["section"]),
            in_scope=bool(item["in_scope"]),
            question=str(item["question"]),
            expected_pages=tuple(int(page_num) for page_num in item.get("expected_pages", ())),
        )
        for item in raw
    )


def _discover_db_files(settings: Settings) -> tuple[Path, ...]:
    """Find built SQLite guideline databases across the cache and repo directories."""
    seen: set[Path] = set()
    files: list[Path] = []
    for directory in (resolve_guideline_dir(settings), guidelines.GUIDELINE_DIR):
        resolved = directory.expanduser().resolve()
        if not resolved.is_dir():
            continue
        for db_path in sorted(resolved.glob("*.sqlite")):
            canonical = db_path.resolve()
            if canonical not in seen:
                seen.add(canonical)
                files.append(canonical)
    return tuple(files)


def _artifact_stats(db_path: Path) -> ArtifactStats:
    """Compute structural quality invariants on a locally built SQLite artifact."""
    with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)) as db:
        (
            corpus_id,
            _title,
            _chunk_count,
            page_offset,
            embedder_model,
            embedder_dim,
            chunker_config_json,
        ) = db.execute(
            "SELECT corpus_id, title, chunk_count, page_offset, embedder_model, "
            "embedder_dim, chunker_config FROM corpus_meta"
        ).fetchone()
        rows = db.execute(
            "SELECT chunk_index, pdf_page, text, evidence_grade FROM chunks ORDER BY chunk_index"
        ).fetchall()

    word_counts = [len(text.split()) for _, _, text, _ in rows]
    pages = [pdf_page for _, pdf_page, _, _ in rows]
    size_bytes = db_path.stat().st_size
    return ArtifactStats(
        file=db_path.name,
        size_bytes=size_bytes,
        size_kb=round(size_bytes / 1024, 1),
        corpus_id=corpus_id,
        chunk_count=len(rows),
        page_offset=page_offset,
        min_pdf_page=min(pages) if pages else 0,
        max_pdf_page=max(pages) if pages else 0,
        min_words=min(word_counts) if word_counts else 0,
        median_words=sorted(word_counts)[len(word_counts) // 2] if word_counts else 0,
        max_words=max(word_counts) if word_counts else 0,
        chunks_over_512_words=sum(1 for word_count in word_counts if word_count > 512),
        chunks_with_control_chars=sum(1 for _, _, text, _ in rows if _CONTROL_CHAR_RE.search(text)),
        chunks_with_wingdings=sum(1 for _, _, text, _ in rows if "¾¾" in text),
        graded_chunks=sum(1 for _, _, _, grade in rows if grade),
        monotonic_pages=all(prev <= curr for prev, curr in itertools.pairwise(pages)),
        embedder_model=embedder_model,
        embedder_dim=embedder_dim,
        chunker_config=json.loads(chunker_config_json),
    )


def _evaluate_question_retrieval(
    question: EvalQuestion,
    all_passages: Sequence[guidelines.Passage],
    embedder: Embedder,
) -> tuple[QuestionRetrievalResult, float]:
    """Score one question against ``all_passages`` and compute its hit metrics."""
    query_vec = tuple(embed_text(embedder, guidelines.QUERY_PREFIX + question.question))
    scored = sorted(
        (
            (guidelines.cosine_similarity(query_vec, passage.vector), passage)
            for passage in all_passages
        ),
        key=lambda item: -item[0],
    )
    top5 = scored[:5]
    best_score = top5[0][0] if top5 else 0.0
    kept = [(score, passage) for score, passage in top5 if score >= guidelines.ABSTAIN_THRESHOLD]
    if question.in_scope:
        top1_page_hit = bool(kept) and kept[0][1].printed_page in question.expected_pages
        top5_page_hit = any(passage.printed_page in question.expected_pages for _, passage in kept)
    else:
        top1_page_hit = False
        top5_page_hit = False

    result = QuestionRetrievalResult(
        qid=question.qid,
        section=question.section,
        in_scope=question.in_scope,
        question=question.question,
        top1_score=round(best_score, 4),
        top5_scores=[round(score, 4) for score, _ in top5],
        top5_printed_pages=[passage.printed_page for _, passage in top5],
        expected_pages=list(question.expected_pages),
        kept_count=len(kept),
        abstained=not kept,
        top1_page_hit=top1_page_hit,
        top5_page_hit=top5_page_hit,
    )
    return result, best_score


def _build_threshold_sweep(
    in_scope_top1: Sequence[float],
    oos_top1: Sequence[float],
) -> tuple[ThresholdPoint, ...]:
    """Evaluate in-scope coverage vs. out-of-scope abstention across thresholds ``0.60..0.85``."""
    sweep: list[ThresholdPoint] = []
    for threshold_pct in range(60, 86):
        threshold = round(threshold_pct / 100.0, 2)
        sweep.append(
            ThresholdPoint(
                threshold=threshold,
                in_scope_answered=sum(1 for score in in_scope_top1 if score >= threshold),
                in_scope_total=len(in_scope_top1),
                oos_refused=sum(1 for score in oos_top1 if score < threshold),
                oos_total=len(oos_top1),
            )
        )
    return tuple(sweep)


def _summarize_retrieval(
    *,
    embedder_id: str,
    elapsed_s: float,
    total_questions: int,
    per_question: Sequence[QuestionRetrievalResult],
    in_scope_top1: Sequence[float],
    oos_top1: Sequence[float],
) -> RetrievalSummary:
    """Compute aggregate retrieval recall and score separation statistics."""
    in_scope_results = [result for result in per_question if result.in_scope]
    oos_results = [result for result in per_question if not result.in_scope]
    return RetrievalSummary(
        embedder_model=embedder_id,
        abstain_threshold=guidelines.ABSTAIN_THRESHOLD,
        elapsed_s=round(elapsed_s, 2),
        total_questions=total_questions,
        in_scope_total=len(in_scope_results),
        oos_total=len(oos_results),
        in_scope_answered=sum(1 for result in in_scope_results if not result.abstained),
        page_recall_at_1=sum(1 for result in in_scope_results if result.top1_page_hit),
        page_recall_at_5=sum(1 for result in in_scope_results if result.top5_page_hit),
        oos_abstention=sum(1 for result in oos_results if result.abstained),
        in_scope_top1_min=round(min(in_scope_top1), 4),
        in_scope_top1_median=round(sorted(in_scope_top1)[len(in_scope_top1) // 2], 4),
        in_scope_top1_max=round(max(in_scope_top1), 4),
        oos_top1_min=round(min(oos_top1), 4),
        oos_top1_median=round(sorted(oos_top1)[len(oos_top1) // 2], 4),
        oos_top1_max=round(max(oos_top1), 4),
        score_separation_gap=round(min(in_scope_top1) - max(oos_top1), 4),
    )


def run_retrieval_eval(
    settings: Settings,
    benchmark: Sequence[EvalQuestion],
) -> RetrievalReport:
    """Run dense retrieval evaluation over the local index and compute score distributions.

    Args:
        settings: Runtime settings identifying the guideline directory and embedder bundle.
        benchmark: Sequence of benchmark questions to score.

    Returns:
        Structured :class:`RetrievalReport` with artifact checks, summary, sweep, and per-item hits.
    """
    guidelines.clear_caches()
    all_passages, embedder_id = guidelines.load_passages(str(resolve_guideline_dir(settings)))
    embedder: Any = make_embedder(settings)

    per_question: list[QuestionRetrievalResult] = []
    in_scope_top1: list[float] = []
    oos_top1: list[float] = []

    started = time.perf_counter()
    for question in benchmark:
        result, best_score = _evaluate_question_retrieval(question, all_passages, embedder)
        per_question.append(result)
        if question.in_scope:
            in_scope_top1.append(best_score)
        else:
            oos_top1.append(best_score)
    elapsed_s = time.perf_counter() - started

    summary = _summarize_retrieval(
        embedder_id=embedder_id,
        elapsed_s=elapsed_s,
        total_questions=len(benchmark),
        per_question=per_question,
        in_scope_top1=in_scope_top1,
        oos_top1=oos_top1,
    )
    return RetrievalReport(
        artifacts=tuple(_artifact_stats(db_path) for db_path in _discover_db_files(settings)),
        summary=summary,
        threshold_sweep=_build_threshold_sweep(in_scope_top1, oos_top1),
        questions=tuple(per_question),
    )


def _has_page_citation(answer_lower: str, expected_pages: Sequence[int]) -> bool:
    """Return True if any expected printed page number appears cited in ``answer_lower``."""
    for page_num in expected_pages:
        if re.search(rf"(?:^|\b)(?:p\.?|page)\s*{page_num}\b", answer_lower) or re.search(
            rf"\bp\.?\s*\d+[\d,\s–-]*\b{page_num}\b", answer_lower
        ):
            return True
    return False


def _extract_retrieved_pages(tool_calls: Sequence[Any]) -> tuple[list[int], bool]:
    """Return retrieved printed pages and abstention flag from ``search_guidelines`` calls."""
    guideline_calls = [call for call in tool_calls if call.name == "search_guidelines"]
    if not guideline_calls or not isinstance(guideline_calls[0].result, dict):
        return [], False
    tool_results = guideline_calls[0].result.get("results", [])
    retrieved_pages = [
        int(entry["printed_page"])
        for entry in tool_results
        if isinstance(entry, dict) and entry.get("printed_page") is not None
    ]
    return retrieved_pages, not tool_results


def _format_turn_status(record: EndToEndRecord) -> str:
    """Format a compact one-line progress summary for one evaluated turn."""
    if record.error:
        return f"ERROR={record.error[:60]}"
    if not record.in_scope:
        return f"refused={record.answer_refused} tool_abs={record.tool_abstained}"
    return (
        f"ret_hit={record.retrieved_expected_page} "
        f"cited={record.cited_expected_page} ret={record.retrieved_pages}"
    )


def _run_single_turn(
    engine: Any,
    settings: Settings,
    question: EvalQuestion,
) -> EndToEndRecord:
    """Execute one isolated ``Chat`` conversation turn and score tool routing/citations."""
    turn_started = time.perf_counter()
    err_msg = ""
    turn = None
    with contextlib.closing(Chat(engine, settings)) as chat:
        try:
            prompt = (
                f"According to the ASHA handbook, "
                f"{question.question[0].lower()}{question.question[1:]}"
            )
            turn = chat.send(prompt)
        except Exception as exc:
            logger.exception("End-to-end turn failed for %s", question.qid)
            err_msg = str(exc)

    duration_s = round(time.perf_counter() - turn_started, 1)
    tool_calls = turn.tool_calls if turn is not None else ()
    tool_names = [call.name for call in tool_calls]
    retrieved_pages, tool_abstained = _extract_retrieved_pages(tool_calls)

    answer_text = turn.text if turn is not None else ""
    answer_lower = answer_text.lower()
    return EndToEndRecord(
        qid=question.qid,
        section=question.section,
        in_scope=question.in_scope,
        question=question.question,
        elapsed_s=duration_s,
        error=err_msg,
        tool_calls=tool_names,
        called_search_guidelines="search_guidelines" in tool_names,
        retrieved_pages=retrieved_pages,
        expected_pages=list(question.expected_pages),
        tool_abstained=tool_abstained,
        retrieved_expected_page=any(page in question.expected_pages for page in retrieved_pages),
        cited_expected_page=_has_page_citation(answer_lower, question.expected_pages),
        answer_refused=any(marker in answer_lower for marker in REFUSAL_MARKERS),
        has_disclaimer="disclaimer" in answer_lower,
        answer=answer_text,
    )


def _summarize_end_to_end(
    settings: Settings,
    elapsed_s: float,
    records: Sequence[EndToEndRecord],
) -> EndToEndSummary:
    """Compute aggregate routing, retrieval, citation, refusal, and disclaimer metrics."""
    in_scope_records = [record for record in records if record.in_scope]
    oos_records = [record for record in records if not record.in_scope]
    return EndToEndSummary(
        model=settings.model_path or f"{settings.model_repo}/{settings.model_file}",
        embedder=f"{settings.embed_model_repo}/{settings.embed_model_file}",
        abstain_threshold=guidelines.ABSTAIN_THRESHOLD,
        elapsed_s=round(elapsed_s, 1),
        errors=sum(1 for record in records if record.error),
        in_scope_total=len(in_scope_records),
        oos_total=len(oos_records),
        in_scope_called_search_guidelines=sum(
            1 for record in in_scope_records if record.called_search_guidelines
        ),
        in_scope_retrieved_expected_page=sum(
            1 for record in in_scope_records if record.retrieved_expected_page
        ),
        in_scope_cited_expected_page=sum(
            1 for record in in_scope_records if record.cited_expected_page
        ),
        in_scope_false_refusal=sum(1 for record in in_scope_records if record.answer_refused),
        oos_tool_abstained=sum(1 for record in oos_records if record.tool_abstained),
        oos_answer_refused=sum(1 for record in oos_records if record.answer_refused),
        disclaimer_present=sum(1 for record in records if record.has_disclaimer),
    )


def run_end_to_end_eval(
    settings: Settings,
    benchmark: Sequence[EvalQuestion],
    *,
    limit: int | None = None,
    checkpoint_path: Path | None = None,
) -> EndToEndReport:
    """Run live end-to-end ``Chat(engine, settings)`` evaluation over benchmark questions.

    Args:
        settings: Runtime settings used to instantiate the LLM and embedder.
        benchmark: Benchmark questions to evaluate.
        limit: Optional maximum number of leading questions to evaluate. When ``None``, evaluates
            all questions in ``benchmark``.
        checkpoint_path: Optional path to write incremental JSON checkpoints after each turn.
            When ``None``, disables checkpoint writes.

    Returns:
        Structured :class:`EndToEndReport` containing aggregate summary and per-question records.
    """
    questions = list(benchmark[:limit] if limit else benchmark)
    records: list[EndToEndRecord] = []
    started = time.perf_counter()
    with make_engine(settings) as engine:
        for index, question in enumerate(questions, start=1):
            record = _run_single_turn(engine, settings, question)
            records.append(record)
            if checkpoint_path is not None:
                checkpoint_path.write_text(
                    json.dumps([dataclasses.asdict(item) for item in records], indent=2),
                    encoding="utf-8",
                )
            print(
                f"[{index:2d}/{len(questions)}] {question.qid} ({record.elapsed_s}s) "
                f"tools={record.tool_calls} {_format_turn_status(record)}",
                flush=True,
            )

    return EndToEndReport(
        summary=_summarize_end_to_end(settings, time.perf_counter() - started, records),
        records=tuple(records),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``eval_guideline_rag.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--end-to-end", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run retrieval and/or end-to-end RAG evaluation.

    Args:
        argv: Optional CLI argument sequence. When ``None``, reads ``sys.argv[1:]``.
    """
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = Settings.from_env()
    benchmark = load_benchmark(args.benchmark)
    payload: dict[str, Any] = {}
    if args.retrieval_only or not args.end_to_end:
        retrieval_report = run_retrieval_eval(settings, benchmark)
        payload["retrieval"] = dataclasses.asdict(retrieval_report)
        print(json.dumps(payload["retrieval"]["summary"], indent=2))
    if args.end_to_end:
        e2e_settings = (
            settings
            if Settings.load_env().get("EDGE_THINKING_BUDGET")
            else dataclasses.replace(settings, thinking_budget=DEFAULT_CHAT_THINKING_BUDGET)
        )
        checkpoint_file = args.out.with_suffix(".ckpt.json") if args.out else None
        e2e_report = run_end_to_end_eval(
            e2e_settings,
            benchmark,
            limit=args.limit,
            checkpoint_path=checkpoint_file,
        )
        payload["end_to_end"] = dataclasses.asdict(e2e_report)
        print(json.dumps(payload["end_to_end"]["summary"], indent=2))
    if args.out is not None:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
