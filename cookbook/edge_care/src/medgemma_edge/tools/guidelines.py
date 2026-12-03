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

"""Offline guideline lookup: dense retrieval over local guideline indexes, with page citations.

Each ``*.sqlite`` in the local guideline cache (default ``~/.cache/medgemma_edge/guidelines``, or
``EDGE_GUIDELINE_DIR``, plus optional custom indexes placed in ``data/guidelines/``) holds indexed
passages of one guideline (``chunks``: text + PDF page + optional evidence grade) and one
EmbeddingGemma 2 vector per passage (``embeddings``), built locally from
``data/guidelines/MANIFEST.json`` via ``python -m medgemma_edge download`` (or
``scripts/build_guideline_index.py``). At run time the query is embedded with the same model through
LiteRT-LM (in-process, ~0.1 s on CPU) and ranked by cosine similarity in pure Python locally on the
device. Configured corpus:

  asha_hbyc  Handbook for ASHA on Home Based Care for Young Child (NHSRC & MoHFW, 2018)

Returned passages must clear ``ABSTAIN_THRESHOLD`` (applied per passage before sorting); when no
passage clears the threshold, ``results`` is empty and the model is instructed to abstain rather
than answer from memory. Surrounding context is reconstructed at query time from adjacent chunks on
the same PDF page, clipped at word boundaries without repeating the matched passage itself.
"""

import contextlib
import functools
import logging
import sqlite3
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medgemma_edge.config import Settings
from medgemma_edge.guideline_index import Embedder, resolve_guideline_dir
from medgemma_edge.model import embed_text, make_embedder
from medgemma_edge.tools.common import TOOL_DISCLAIMER

logger = logging.getLogger(__name__)

GUIDELINE_DIR = Path(__file__).resolve().parents[3] / "data" / "guidelines"
# Cosine similarity below which a passage is not shown. Calibrated on the shipped ASHA HBYC
# corpus with EmbeddingGemma 2 270M (60-question benchmark: 50 in-scope top-1 scores 0.752-0.877,
# 10 out-of-scope top-1 scores 0.562-0.729; 0.74 sits mid-band with ~0.011 margin on both sides).
ABSTAIN_THRESHOLD = 0.74
# Word-boundary caps keeping tool responses inside LiteRT-LM's default 4K-token KV cache
# (which leaves ~2.4K tokens after the system prompt and tool schemas).
MAX_PASSAGE_CHARS = 1300
CONTEXT_CHARS_PER_SIDE = 300
MAX_RESPONSE_CHARS = 4800
# Supported SQLite index schema versions.
SUPPORTED_SCHEMA_VERSIONS = frozenset({1})
# EmbeddingGemma's query-side instruction prefix (documents were embedded with "title: | text:").
QUERY_PREFIX = "task: search result | query: "


@dataclass(frozen=True)
class Passage:
    """One indexed guideline passage with its page numbers and L2-normalised embedding.

    Attributes:
        corpus_id: Short identifier of the guideline corpus (e.g. ``"asha_hbyc"``).
        title: Human-readable title of the source guideline document.
        chunk_index: 0-based sequential chunk index within ``corpus_id``.
        pdf_page: 1-based page number in the source PDF file.
        printed_page: Printed page number in the published book (``pdf_page - page_offset``).
        text: Indexed chunk text (without neighbouring chunks appended).
        vector: Pre-computed 768-dimensional L2-normalised EmbeddingGemma 2 vector.
        evidence_grade: Published recommendation strength/grade if present, otherwise ``""``.
    """

    corpus_id: str
    title: str
    chunk_index: int
    pdf_page: int
    printed_page: int
    text: str
    vector: tuple[float, ...]
    evidence_grade: str = ""


def _clip_head(text: str, limit: int) -> str:
    """Return at most ``limit`` characters from the start of ``text``, cut on a word boundary."""
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return text[: cut if cut > 0 else limit].rstrip() + " …"


def _clip_tail(text: str, limit: int) -> str:
    """Return at most ``limit`` characters from the end of ``text``, cut on a word boundary."""
    if len(text) <= limit:
        return text
    cut = text.find(" ", len(text) - limit)
    return "… " + text[cut if cut != -1 else len(text) - limit :].lstrip()


def _neighbour_context(
    passage: Passage,
    neighbours_by_corpus: Mapping[str, Mapping[int, Passage]],
    limit_per_side: int = CONTEXT_CHARS_PER_SIDE,
) -> str:
    """Assemble bounded surrounding text from same-page neighbours without repeating ``passage``.

    Args:
        passage: Matched guideline passage.
        neighbours_by_corpus: Nested mapping ``corpus_id -> {chunk_index: Passage}``.
        limit_per_side: Character cap for each neighbouring side (clipped on word boundaries).

    Returns:
        Same-page before/after context joined by ``"\\n\\n"``, or ``""`` if no same-page
        neighbours exist.
    """
    neighbours = neighbours_by_corpus.get(passage.corpus_id, {})
    parts: list[str] = []
    before = neighbours.get(passage.chunk_index - 1)
    if before is not None and before.pdf_page == passage.pdf_page:
        parts.append(_clip_tail(before.text, limit_per_side))
    after = neighbours.get(passage.chunk_index + 1)
    if after is not None and after.pdf_page == passage.pdf_page:
        parts.append(_clip_head(after.text, limit_per_side))
    return "\n\n".join(parts)


@functools.lru_cache(maxsize=4)
def load_passages(guideline_dir: str | None = None) -> tuple[tuple[Passage, ...], str]:
    """Load all passages across local SQLite corpora and return their shared embedder ID.

    Args:
        guideline_dir: Optional guideline cache directory override. When ``None``, resolves via
            ``resolve_guideline_dir()``.

    Returns:
        Tuple of ``(passages, embedder_id)`` aggregated across all unique loaded corpora.

    Raises:
        RuntimeError: If no valid SQLite indexes are found or loaded corpora use differing
            embedders.
    """
    primary_dir = Path(guideline_dir).expanduser() if guideline_dir else resolve_guideline_dir()
    search_dirs: list[Path] = []
    for candidate in (primary_dir, GUIDELINE_DIR):
        resolved = candidate.resolve()
        if resolved not in search_dirs:
            search_dirs.append(resolved)

    passages: list[Passage] = []
    embedders: set[str] = set()
    seen_corpora: set[str] = set()
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for db_path in sorted(directory.glob("*.sqlite")):
            with contextlib.closing(
                sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
            ) as db:
                ver_row = db.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
                schema_ver = int(ver_row[0]) if ver_row else 1
                if schema_ver not in SUPPORTED_SCHEMA_VERSIONS:
                    logger.warning(
                        "%s has schema_version=%d (supported: %s); loading anyway.",
                        db_path.name,
                        schema_ver,
                        sorted(SUPPORTED_SCHEMA_VERSIONS),
                    )
                corpus_id, title, page_offset, embedder, dim = db.execute(
                    "SELECT corpus_id, title, page_offset, embedder_model, embedder_dim "
                    "FROM corpus_meta"
                ).fetchone()
                if corpus_id in seen_corpora:
                    logger.debug("Skipping duplicate corpus %r at %s", corpus_id, db_path)
                    continue
                seen_corpora.add(corpus_id)
                rows = db.execute(
                    "SELECT c.chunk_index, c.pdf_page, c.text, "
                    "COALESCE(c.evidence_grade, ''), e.vector "
                    "FROM chunks c JOIN embeddings e ON e.chunk_id = c.id ORDER BY c.chunk_index"
                ).fetchall()
            embedders.add(embedder)
            for chunk_index, pdf_page, text, evidence_grade, blob in rows:
                vector = struct.unpack(f"<{dim}f", blob)
                passages.append(
                    Passage(
                        corpus_id=corpus_id,
                        title=title,
                        chunk_index=int(chunk_index),
                        pdf_page=int(pdf_page),
                        printed_page=int(pdf_page) - int(page_offset),
                        text=text.strip(),
                        vector=vector,
                        evidence_grade=evidence_grade,
                    )
                )
    if not passages:
        dirs_display = ", ".join(str(search_dir) for search_dir in search_dirs)
        raise RuntimeError(
            f"no guideline *.sqlite indexes found in {dirs_display}; "
            "run 'python -m medgemma_edge download' to download and build the local index"
        )
    if len(embedders) != 1:
        raise RuntimeError(f"guideline indexes were built with different embedders: {embedders}")
    return tuple(passages), embedders.pop()


def _neighbours_map(passages: Sequence[Passage]) -> Mapping[str, Mapping[int, Passage]]:
    """Index passages by ``(corpus_id, chunk_index)`` so context lookup stays within one corpus."""
    mapping: dict[str, dict[int, Passage]] = {}
    for passage in passages:
        mapping.setdefault(passage.corpus_id, {})[passage.chunk_index] = passage
    return mapping


@functools.lru_cache(maxsize=4)
def _cached_embedder(settings: Settings) -> Embedder:
    """Validate index embedder parity for ``settings`` and load the cached ``EmbeddingEngine``."""
    _, index_embedder = load_passages(str(resolve_guideline_dir(settings)))
    runtime_embedder = f"{settings.embed_model_repo}/{settings.embed_model_file}"
    if index_embedder != runtime_embedder:
        raise RuntimeError(
            f"guideline indexes were embedded with {index_embedder} but the configured embedder "
            f"is {runtime_embedder}; re-run 'python -m medgemma_edge download' or "
            "'scripts/build_guideline_index.py --reembed'"
        )
    embedder: Embedder = make_embedder(settings)
    return embedder


def get_embedder(settings: Settings | None = None) -> Embedder:
    """Return the ``EmbeddingEngine`` for ``settings`` (or ``Settings.from_env()`` if ``None``).

    Args:
        settings: Optional runtime configuration. When ``None``, loads ``Settings.from_env()``.

    Returns:
        Cached LiteRT-LM embedder compatible with the loaded guideline indexes.
    """
    return _cached_embedder(settings if settings is not None else Settings.from_env())


def clear_caches() -> None:
    """Clear in-process cached guideline passages and embedding engine handles."""
    load_passages.cache_clear()
    _cached_embedder.cache_clear()


def cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    """Compute cosine similarity as the dot product of two L2-normalised vectors.

    Args:
        vector_a: First L2-normalised embedding vector.
        vector_b: Second L2-normalised embedding vector of identical length.

    Returns:
        Cosine similarity dot product in ``[-1.0, 1.0]``.
    """
    return sum(val_a * val_b for val_a, val_b in zip(vector_a, vector_b, strict=True))


def _filter_passages_by_corpus(
    all_passages: Sequence[Passage],
    corpus: str,
) -> tuple[Sequence[Passage], dict[str, Any] | None]:
    """Filter loaded passages by ``corpus``, returning an error payload if unknown."""
    if corpus == "all":
        return all_passages, None
    corpus_key = str(corpus).strip().lower()
    filtered = tuple(passage for passage in all_passages if passage.corpus_id == corpus_key)
    if filtered:
        return filtered, None
    available_corpora = sorted({passage.corpus_id for passage in all_passages})
    choices = ", ".join(available_corpora)
    return (), {
        "error": f"unknown corpus {corpus!r}; use 'all' or one of: {choices}",
        "available_corpora": available_corpora,
        "disclaimer": TOOL_DISCLAIMER,
    }


def _format_search_results(
    scored_passages: Sequence[tuple[float, Passage]],
    neighbours: Mapping[str, Mapping[int, Passage]],
    max_results: int,
) -> list[dict[str, Any]]:
    """Format top-ranked passages with bounded same-page neighbour context inside KV limits."""
    results: list[dict[str, Any]] = []
    used_chars = 0
    for score, passage in scored_passages[:max_results]:
        text = _clip_head(passage.text, MAX_PASSAGE_CHARS)
        if results and used_chars + len(text) > MAX_RESPONSE_CHARS:
            break
        item: dict[str, Any] = {
            "corpus_id": passage.corpus_id,
            "title": passage.title,
            "printed_page": passage.printed_page,
            "pdf_page": passage.pdf_page,
            "text": text,
            "score": round(score, 3),
        }
        used_chars += len(text)
        context = _neighbour_context(passage, neighbours)
        if context and used_chars + len(context) <= MAX_RESPONSE_CHARS:
            item["context"] = context
            used_chars += len(context)
        if passage.evidence_grade:
            item["evidence_grade"] = passage.evidence_grade
        results.append(item)
    return results


def _search_guidelines_with_settings(
    query: str,
    corpus: str = "all",
    max_results: int = 5,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute dense guideline search using the embedder configured by ``settings``."""
    query = str(query).strip()
    if not query:
        return {"error": "query must not be empty", "disclaimer": TOOL_DISCLAIMER}
    try:
        max_results = max(1, min(5, int(max_results)))
    except (TypeError, ValueError):
        max_results = 5

    effective_settings = settings if settings is not None else Settings.from_env()
    try:
        all_passages, _ = load_passages(str(resolve_guideline_dir(effective_settings)))
    except Exception as exc:
        logger.exception("Failed to load guideline indexes")
        return {"error": f"guideline index unavailable: {exc}", "disclaimer": TOOL_DISCLAIMER}

    passages, corpus_error = _filter_passages_by_corpus(all_passages, corpus)
    if corpus_error is not None:
        return corpus_error

    try:
        embedder = get_embedder() if settings is None else get_embedder(effective_settings)
        query_vector = tuple(embed_text(embedder, QUERY_PREFIX + query))
    except Exception as exc:
        logger.exception("Guideline query embedding failed")
        return {
            "error": f"embedding service unavailable: {exc}",
            "disclaimer": TOOL_DISCLAIMER,
        }

    # Apply the per-passage relevance floor before sorting so below-threshold passages are
    # filtered out before ranking and weak hits are not returned behind a stronger one.
    above_floor = [
        (score, passage)
        for passage in passages
        if (score := cosine_similarity(query_vector, passage.vector)) >= ABSTAIN_THRESHOLD
    ]
    above_floor.sort(key=lambda item: -item[0])

    results = _format_search_results(above_floor, _neighbours_map(all_passages), max_results)
    return {
        "query": query,
        "results": results,
        "note": None if results else "No matching passage; do not answer from memory.",
        "disclaimer": TOOL_DISCLAIMER,
    }


def search_guidelines(query: str, corpus: str = "all", max_results: int = 5) -> dict[str, Any]:
    """Search the local clinical guidelines and return matching passages with page citations.

    Corpus: "asha_hbyc" (Handbook for ASHA on Home Based Care for Young Child, NHSRC & MoHFW,
    2018: community-based young child care in India — nutrition, breastfeeding, anaemia, growth
    monitoring, immunization, WASH, and home-based sick child triage for danger signs, fever,
    acute respiratory infection / pneumonia, and diarrhoea). Cite relevant returned excerpts
    (even if they address only part of the question) with their printed page number in the form
    ``(p.<printed_page>)``; if ``results`` is empty, state that the guidelines have no matching
    passage instead of answering from memory.

    Args:
        query: Clinical question, e.g. "how should childhood pneumonia with chest indrawing be
            classified and managed".
        corpus: Leave as "all" (default) to search all loaded guidelines; pass a corpus ID only
            to restrict the search to one that a previous result or error listed.
        max_results: Number of passages to return (1-5).

    Returns:
        Dictionary containing ranked ``results`` (with ``printed_page``, indexed ``text``, and
        bounded same-page ``context`` when present), an abstention ``note`` when no passage clears
        ``ABSTAIN_THRESHOLD``, and ``disclaimer``.
    """
    return _search_guidelines_with_settings(query, corpus=corpus, max_results=max_results)


def make_search_guidelines(settings: Settings) -> Callable[..., dict[str, Any]]:
    """Bind ``settings`` to ``search_guidelines`` while preserving its LiteRT-LM tool schema.

    Args:
        settings: Runtime configuration used to load the guideline embedder.

    Returns:
        A tool callable with the same name, signature, type annotations, and docstring as
        ``search_guidelines``.
    """

    def bound_search_guidelines(
        query: str, corpus: str = "all", max_results: int = 5
    ) -> dict[str, Any]:
        return _search_guidelines_with_settings(
            query, corpus=corpus, max_results=max_results, settings=settings
        )

    bound_search_guidelines.__name__ = search_guidelines.__name__
    bound_search_guidelines.__qualname__ = search_guidelines.__qualname__
    bound_search_guidelines.__doc__ = search_guidelines.__doc__
    bound_search_guidelines.__annotations__ = dict(search_guidelines.__annotations__)
    return bound_search_guidelines
