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

"""Offline guideline download, indexing, table-repair, and retrieval tests.

All unit and retrieval tests build small synthetic SQLite indexes in ``tmp_path``
using mock embedder vectors so the test suite passes on a clean checkout without
downloading external clinical handbooks or storing copyrighted handbook text.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import sqlite3
import subprocess
import sys
import types
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from medgemma_edge import guideline_index
from medgemma_edge.config import DEFAULT_MODEL_FILE, EMBED_MODEL_FILE, EMBED_MODEL_REPO, Settings
from medgemma_edge.tools import guidelines
from medgemma_edge.tools.guidelines import (
    ABSTAIN_THRESHOLD,
    CONTEXT_CHARS_PER_SIDE,
    GUIDELINE_DIR,
    Passage,
    search_guidelines,
)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")
_DEFAULT_EMBEDDER_ID = f"{EMBED_MODEL_REPO}/{EMBED_MODEL_FILE}"


class _FakeEmbedResult:
    """Typed fake LiteRT embedding result."""

    def __init__(self, vector: Sequence[float]) -> None:
        self.embedding = list(vector)


class _FakeEmbedder:
    """Typed fake LiteRT ``EmbeddingEngine`` implementing ``guideline_index.Embedder``."""

    def __init__(self, vector: Sequence[float] = (0.0, 0.0, 0.0, 0.0)) -> None:
        self._vector = list(vector)

    def compute_embedding(self, text: str, options: Any = None) -> _FakeEmbedResult:
        del text, options
        return _FakeEmbedResult(self._vector)


class _FakeChunk:
    """Typed fake chonkie chunk slice."""

    def __init__(self, text: str, start_index: int, end_index: int) -> None:
        self.text = text
        self.start_index = start_index
        self.end_index = end_index


class _FakeChunker:
    """Typed fake ``TextChunker`` returning one chunk spanning the whole document."""

    def __init__(self, config: dict[str, guideline_index.ChunkConfigValue] | None = None) -> None:
        self.config = config or {"strategy": "SemanticChunker", "threshold": 0.7}

    def chunk(self, text: str) -> Sequence[_FakeChunk]:
        return (_FakeChunk(text=text, start_index=0, end_index=len(text)),)


class _FakeDoclingBaseModelsModule(types.ModuleType):
    """Typed fake module for ``docling.datamodel.base_models``."""

    def __init__(self) -> None:
        super().__init__("docling.datamodel.base_models")
        self.InputFormat = types.SimpleNamespace(PDF="pdf")


class _FakeDoclingPipelineOptionsModule(types.ModuleType):
    """Typed fake module for ``docling.datamodel.pipeline_options``."""

    def __init__(self) -> None:
        super().__init__("docling.datamodel.pipeline_options")

    @staticmethod
    def PdfPipelineOptions(**kwargs: Any) -> types.SimpleNamespace:
        return types.SimpleNamespace(**kwargs)


class _FakeDoclingDocumentConverterModule(types.ModuleType):
    """Typed fake module for ``docling.document_converter``."""

    def __init__(self, *, fail_convert: bool) -> None:
        super().__init__("docling.document_converter")

        class _Converter:
            def __init__(self, **kwargs: Any) -> None:
                del kwargs

            def convert(self, path: str) -> Any:
                del path
                if fail_convert:
                    raise RuntimeError("docling parse error")
                return types.SimpleNamespace(document=types.SimpleNamespace(pages={1: object()}))

        self.DocumentConverter = _Converter

    @staticmethod
    def PdfFormatOption(**kwargs: Any) -> types.SimpleNamespace:
        return types.SimpleNamespace(**kwargs)


def _basis(idx: int, dim: int = 768) -> list[float]:
    vec = [0.0] * dim
    vec[idx] = 1.0
    return vec


def _fake_embedder(monkeypatch: pytest.MonkeyPatch, vector: Sequence[float]) -> None:
    monkeypatch.setattr(guidelines, "get_embedder", lambda settings=None: _FakeEmbedder(vector))


def _write_synthetic_index(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    corpus_id: str = "synth_care",
    title: str = "Synthetic Clinical Protocol (2026)",
    page_offset: int = 10,
    texts: Sequence[tuple[int, str]] | None = None,
) -> Path:
    """Create a synthetic SQLite guideline index in ``directory`` with unit basis vectors."""
    items = (
        list(texts)
        if texts is not None
        else [
            (20, "Protocol Alpha: check fluid status every 4 hours and record oral intake."),
            (20, "Protocol Beta: monitor respiratory rate over 60 seconds using a timer."),
            (21, "Protocol Gamma: schedule a clinic follow-up visit after 48 hours."),
        ]
    )
    vec_iter = iter(_basis(idx) for idx in range(len(items)))
    monkeypatch.setattr(guideline_index, "make_embedder", lambda s: _FakeEmbedder())
    monkeypatch.setattr(guideline_index, "embed_text", lambda e, t: next(vec_iter))

    db_path = directory / f"{corpus_id}.sqlite"
    guideline_index.write_pdf_index(
        db_path,
        items,
        metadata=guideline_index.CorpusMetadata(
            corpus_id=corpus_id,
            title=title,
            publisher="Synthetic Health Board",
            year=2026,
            url="https://example.org/protocol.pdf",
            scope="Synthetic test protocol",
            page_offset=page_offset,
        ),
        chunker_config={"strategy": "SemanticChunker", "chunk_size": 512, "threshold": 0.7},
        settings=Settings(),
    )
    return db_path


@pytest.fixture(autouse=True)
def _reset_guideline_caches() -> Iterator[None]:
    """Ensure LRU caches in ``tools/guidelines.py`` stay isolated between tests."""
    guidelines.clear_caches()
    yield
    guidelines.clear_caches()


@pytest.fixture
def synth_guideline_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Populate a temporary guideline cache directory and activate ``EDGE_GUIDELINE_DIR``."""
    _write_synthetic_index(tmp_path, monkeypatch)
    monkeypatch.setenv("EDGE_GUIDELINE_DIR", str(tmp_path))
    guidelines.clear_caches()
    yield tmp_path


# ---------------------------------------------------------------------------
# 1. Repository hygiene & declarative manifest / benchmark invariants
# ---------------------------------------------------------------------------


def test_no_handbook_blobs_or_answers_are_committed() -> None:
    assert not list(GUIDELINE_DIR.glob("*.sqlite"))
    assert not list(GUIDELINE_DIR.glob("*.CARD.md"))
    assert not list(GUIDELINE_DIR.glob("*.pdf"))

    manifest = json.loads((GUIDELINE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] >= 2
    entries = {entry["corpus_id"]: entry for entry in manifest["corpora"]}
    assert set(entries) == {"asha_hbyc"}
    asha_entry = entries["asha_hbyc"]
    assert asha_entry["url"].startswith("https://")
    assert re.fullmatch(r"[0-9a-f]{64}", asha_entry["source_sha256"])
    assert asha_entry["page_offset"] == 12
    assert "sha256" not in asha_entry
    assert "size_bytes" not in asha_entry
    assert "chunk_count" not in asha_entry

    benchmark_path = GUIDELINE_DIR.parents[1] / "scripts" / "benchmark_questions.json"
    questions = json.loads(benchmark_path.read_text(encoding="utf-8"))
    assert len(questions) == 60
    assert sum(1 for item in questions if item["in_scope"]) == 50
    assert sum(1 for item in questions if not item["in_scope"]) == 10
    expected_keys = {"qid", "section", "in_scope", "question", "expected_pages"}
    for item in questions:
        assert set(item) == expected_keys
        assert all(
            isinstance(page_num, int) and page_num > 0 for page_num in item["expected_pages"]
        )


# ---------------------------------------------------------------------------
# 2. Retrieval, filtering, abstention, error handling & neighbour context
# ---------------------------------------------------------------------------


def test_synthetic_corpus_loads_and_ranks_matching_passage_first(
    monkeypatch: pytest.MonkeyPatch, synth_guideline_env: Path
) -> None:
    passages, embedder_id = guidelines.load_passages(str(synth_guideline_env))
    assert embedder_id == _DEFAULT_EMBEDDER_ID
    assert {passage.corpus_id for passage in passages} == {"synth_care"}
    assert len(passages) == 3
    assert all(len(passage.vector) == 768 for passage in passages)
    assert all(passage.pdf_page - passage.printed_page == 10 for passage in passages)

    _fake_embedder(monkeypatch, passages[0].vector)
    result = search_guidelines("fluid status", max_results=3)
    top = result["results"][0]
    assert top["score"] == pytest.approx(1.0, abs=1e-3)
    assert top["corpus_id"] == "synth_care"
    assert top["printed_page"] == passages[0].printed_page
    assert top["text"].startswith(passages[0].text[:30])
    assert result["note"] is None
    assert "disclaimer" in result


def test_corpus_filter_and_dynamic_error_message(
    monkeypatch: pytest.MonkeyPatch, synth_guideline_env: Path
) -> None:
    del synth_guideline_env
    _fake_embedder(monkeypatch, _basis(0))
    ok = search_guidelines("fluid status", corpus="synth_care", max_results=5)
    assert ok["results"]
    assert all(hit["corpus_id"] == "synth_care" for hit in ok["results"])

    bad = search_guidelines("fluid status", corpus="nope")
    assert "error" in bad
    assert "synth_care" in bad["error"]
    assert bad["available_corpora"] == ["synth_care"]
    assert "disclaimer" in bad


def test_abstains_below_threshold(
    monkeypatch: pytest.MonkeyPatch, synth_guideline_env: Path
) -> None:
    del synth_guideline_env
    _fake_embedder(monkeypatch, [0.0] * 768)
    result = search_guidelines("anything")
    assert result["results"] == []
    assert "do not answer from memory" in result["note"]
    assert 0.5 < ABSTAIN_THRESHOLD < 0.9


def test_per_passage_floor_drops_weak_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    p_strong = Passage("c", "T", 0, 10, 10, "strong match", (1.0, 0.0, 0.0, 0.0))
    p_weak = Passage("c", "T", 1, 11, 11, "weak match", (0.0, 1.0, 0.0, 0.0))
    monkeypatch.setattr(
        guidelines,
        "load_passages",
        lambda *_args, **_kwargs: ((p_strong, p_weak), "fake.litertlm"),
    )
    _fake_embedder(monkeypatch, [1.0, 0.0, 0.0, 0.0])

    res = search_guidelines("strong", max_results=5)
    assert [hit["text"] for hit in res["results"]] == ["strong match"]


@pytest.mark.parametrize("max_results", [1, 5, 50])
def test_per_passage_floor_cannot_be_bypassed_by_max_results(
    monkeypatch: pytest.MonkeyPatch, max_results: int
) -> None:
    p_strong = Passage("c", "T", 0, 10, 10, "strong match", (1.0, 0.0, 0.0, 0.0))
    p_weak = Passage("c", "T", 1, 11, 11, "weak match", (0.0, 1.0, 0.0, 0.0))
    monkeypatch.setattr(
        guidelines,
        "load_passages",
        lambda *_args, **_kwargs: ((p_strong, p_weak), "fake.litertlm"),
    )
    _fake_embedder(monkeypatch, [0.0, 0.0, 1.0, 0.0])
    assert search_guidelines("unrelated", max_results=max_results)["results"] == []


def test_empty_query_is_an_error() -> None:
    res = search_guidelines("   ")
    assert "error" in res
    assert "disclaimer" in res


def test_missing_index_dir_returns_setup_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EDGE_GUIDELINE_DIR", str(tmp_path))
    guidelines.clear_caches()
    res = search_guidelines("any clinical query")
    assert "error" in res
    assert "python -m medgemma_edge download" in res["error"]
    assert "disclaimer" in res


def test_max_results_is_clamped(monkeypatch: pytest.MonkeyPatch, synth_guideline_env: Path) -> None:
    del synth_guideline_env
    _fake_embedder(monkeypatch, _basis(0))
    assert len(search_guidelines("x", max_results=cast(int, "99"))["results"]) <= 5
    assert len(search_guidelines("x", max_results=0)["results"]) == 1


def test_embedder_mismatch_is_detected(
    monkeypatch: pytest.MonkeyPatch, synth_guideline_env: Path
) -> None:
    del synth_guideline_env
    guidelines.clear_caches()
    monkeypatch.setenv("EDGE_EMBED_MODEL_FILE", "some-other-model.litertlm")
    with pytest.raises(RuntimeError, match="re-run 'python -m medgemma_edge download'"):
        guidelines.get_embedder()


def test_embedder_failure_returns_structured_error(
    monkeypatch: pytest.MonkeyPatch, synth_guideline_env: Path
) -> None:
    del synth_guideline_env

    def broken_embedder(settings: Settings | None = None) -> guideline_index.Embedder:
        del settings
        raise RuntimeError("embedder crashed")

    monkeypatch.setattr(guidelines, "get_embedder", broken_embedder)
    res = search_guidelines("fluid status")
    assert "error" in res
    assert "embedder crashed" in res["error"]
    assert "disclaimer" in res


def test_neighbour_context_same_page_bounded_and_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = Passage("a", "A", 0, 50, 38, "alpha " * 120, (0.0, 0.0, 0.0, 1.0))
    middle = Passage("a", "A", 1, 50, 38, "TARGET PASSAGE", (1.0, 0.0, 0.0, 0.0))
    after = Passage("a", "A", 2, 50, 38, "omega " * 120, (0.0, 1.0, 0.0, 0.0))
    next_page = Passage("a", "A", 3, 51, 39, "DIFFERENT PAGE", (0.0, 0.0, 1.0, 0.0))
    other_corpus = Passage("b", "B", 0, 50, 38, "OTHER CORPUS", (0.0, 0.0, 1.0, 0.0))
    monkeypatch.setattr(
        guidelines,
        "load_passages",
        lambda *_args, **_kwargs: (
            (before, middle, after, next_page, other_corpus),
            "fake.litertlm",
        ),
    )

    _fake_embedder(monkeypatch, [1.0, 0.0, 0.0, 0.0])
    ctx = search_guidelines("middle")["results"][0]["context"]
    assert "TARGET PASSAGE" not in ctx
    assert "OTHER CORPUS" not in ctx
    assert "DIFFERENT PAGE" not in ctx
    parts = ctx.split("\n\n")
    assert len(parts) == 2
    assert parts[0].startswith("… ")
    assert parts[1].endswith(" …")
    assert len(parts[0]) <= CONTEXT_CHARS_PER_SIDE + 4
    assert len(parts[1]) <= CONTEXT_CHARS_PER_SIDE + 4

    _fake_embedder(monkeypatch, [0.0, 1.0, 0.0, 0.0])
    ctx_after = search_guidelines("after")["results"][0]["context"]
    assert "TARGET PASSAGE" in ctx_after
    assert "DIFFERENT PAGE" not in ctx_after


def test_response_budget_prevents_context_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    long_text = "word " * 400
    big_passages = tuple(
        Passage("a", "A", idx, 20 + idx, 8 + idx, long_text, (1.0, 0.0)) for idx in range(5)
    )
    monkeypatch.setattr(
        guidelines, "load_passages", lambda *_args, **_kwargs: (big_passages, "fake.litertlm")
    )
    _fake_embedder(monkeypatch, [1.0, 0.0])

    res = search_guidelines("word", max_results=5)
    assert res["results"]
    total = sum(len(hit["text"]) + len(hit.get("context", "")) for hit in res["results"])
    assert total <= guidelines.MAX_RESPONSE_CHARS
    assert all(len(hit["text"]) <= guidelines.MAX_PASSAGE_CHARS + 2 for hit in res["results"])


# ---------------------------------------------------------------------------
# 3. Download verification, Table 9 repair & local index build orchestration
# ---------------------------------------------------------------------------


def test_resolve_guideline_dir_default_and_override(tmp_path: Path) -> None:
    default_dir = guideline_index.resolve_guideline_dir(Settings())
    assert default_dir == Path.home() / ".cache" / "medgemma_edge" / "guidelines"

    override = guideline_index.resolve_guideline_dir(Settings(guideline_dir=str(tmp_path)))
    assert override == tmp_path


@pytest.mark.parametrize("unsafe_url", ["http://example.org/sample.pdf", "file:///etc/passwd"])
def test_download_and_verify_pdf_rejects_non_https(tmp_path: Path, unsafe_url: str) -> None:
    dest = tmp_path / "cache" / "unsafe.pdf"
    with pytest.raises(ValueError, match="only 'https'"):
        guideline_index.download_and_verify_pdf(unsafe_url, dest, "0" * 64)
    assert not dest.exists()


def test_download_and_verify_pdf_caches_checks_sha256_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"%PDF-1.4\nsynthetic test payload\n"
    expected_sha = hashlib.sha256(payload).hexdigest()
    requests_seen: list[str] = []

    def fake_urlopen(req: Any, timeout: float = 0) -> io.BytesIO:
        del timeout
        requests_seen.append(req.headers.get("User-agent", ""))
        return io.BytesIO(payload)

    monkeypatch.setattr(guideline_index.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "cache" / "sample.pdf"

    out = guideline_index.download_and_verify_pdf(
        "https://example.org/sample.pdf", dest, expected_sha
    )
    assert out == dest
    assert dest.read_bytes() == payload
    assert len(requests_seen) == 1
    assert "medgemma-edge" in requests_seen[0]

    # Second call with matching cached file makes zero network requests.
    guideline_index.download_and_verify_pdf("https://example.org/sample.pdf", dest, expected_sha)
    assert len(requests_seen) == 1

    # Mismatched digest fails loudly and leaves zero temp/target files behind.
    bad_dest = tmp_path / "cache" / "bad.pdf"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        guideline_index.download_and_verify_pdf("https://example.org/bad.pdf", bad_dest, "0" * 64)
    assert not bad_dest.exists()
    assert not list((tmp_path / "cache").glob("*.tmp"))

    # Payloads exceeding max_bytes fail loudly and clean up the temporary file.
    oversize_dest = tmp_path / "cache" / "oversize.pdf"
    with pytest.raises(ValueError, match="max_bytes limit"):
        guideline_index.download_and_verify_pdf(
            "https://example.org/oversize.pdf", oversize_dest, expected_sha, max_bytes=10
        )
    assert not oversize_dest.exists()
    assert not list((tmp_path / "cache").glob("*.tmp"))

    # Network errors before opening a temp file leave zero .tmp files behind.
    def broken_urlopen(req: Any, timeout: float = 0) -> io.BytesIO:
        del req, timeout
        raise OSError("network down")

    monkeypatch.setattr(guideline_index.urllib.request, "urlopen", broken_urlopen)
    with pytest.raises(OSError, match="network down"):
        guideline_index.download_and_verify_pdf(
            "https://example.org/down.pdf", bad_dest, expected_sha
        )
    assert not bad_dest.exists()
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_repair_table_9_p54_fixes_row_shift_and_is_idempotent() -> None:
    shifted = (
        "Table 9 - Classification for appropriate management for childhood pneumonia\n\n"
        "| Signs/Symptoms | Status | Action to be taken |\n"
        "| - | - | - |\n"
        "| Presence of any general danger sign - · Not able to drink or "
        "Lethargic or unconscious or | Severe Pneumonia or Very Severe Disease | "
        "· Refer URGENTLY |\n"
        "| Chest indrawing Fast breathing | Pneumonia | · Follow-up in 2 days. |"
    )
    repaired = guideline_index.repair_table_9_p54(shifted)
    assert "Lethargic or unconscious or · Chest indrawing | Severe Pneumonia" in repaired
    assert "\n| Fast breathing | Pneumonia |" in repaired
    assert "\n| Chest indrawing Fast breathing" not in repaired
    # Calling twice must be a strict no-op.
    assert guideline_index.repair_table_9_p54(repaired) == repaired

    # Another table lacking the Table 9 markers should remain unmodified.
    unrelated = (
        "Table 15 - Unrelated clinical score\n\n"
        "| Presence of any general danger sign or | Severe Disease | Refer |\n"
        "| Chest indrawing Fast breathing | Moderate | Observe |"
    )
    assert guideline_index.repair_table_9_p54(unrelated) == unrelated


def test_ensure_guideline_indexes_skips_valid_reembeds_and_checks_build_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_file = tmp_path / "MANIFEST.json"
    manifest_file.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "chunking": {"chunk_size_words": 512, "semantic_threshold": 0.7},
                "corpora": [
                    {
                        "corpus_id": "mini",
                        "file": "mini.sqlite",
                        "pdf_filename": "mini.pdf",
                        "title": "Mini Protocol",
                        "url": "https://example.org/mini.pdf",
                        "source_sha256": "0" * 64,
                        "page_offset": 0,
                        "excluded_pdf_pages": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "out"
    cache_dir.mkdir()
    _write_synthetic_index(cache_dir, monkeypatch, corpus_id="mini", title="Mini Protocol")

    # 1. Valid index matching active embedder: skips without touching make_embedder.
    def fail_make_embedder(settings: Settings) -> guideline_index.Embedder:
        del settings
        pytest.fail("should not load embedder when cache is valid")

    monkeypatch.setattr(guideline_index, "make_embedder", fail_make_embedder)
    built = guideline_index.ensure_guideline_indexes(
        Settings(guideline_dir=str(cache_dir)), manifest_path=manifest_file
    )
    assert built == (cache_dir / "mini.sqlite",)

    # 2. Embedder model switch re-embeds in-place without PDF download or [guidelines-build].
    reembedded: list[str] = []

    def record_embed(embedder: Any, text: str) -> list[float]:
        del embedder
        reembedded.append(text)
        return [1.0, 1.0, 1.0, 1.0]

    monkeypatch.setattr(guideline_index, "make_embedder", lambda s: _FakeEmbedder())
    monkeypatch.setattr(guideline_index, "embed_text", record_embed)
    new_settings = Settings(guideline_dir=str(cache_dir), embed_model_file="new-embedder.litertlm")
    guideline_index.ensure_guideline_indexes(new_settings, manifest_path=manifest_file)
    assert len(reembedded) == 3

    # 3. Missing index + missing [guidelines-build] fails early with actionable error.
    (cache_dir / "mini.sqlite").unlink()
    monkeypatch.setattr(guideline_index.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(guideline_index.MissingBuildDepsError, match="guidelines-build"):
        guideline_index.ensure_guideline_indexes(new_settings, manifest_path=manifest_file)


def test_ensure_guideline_indexes_download_and_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_bytes = b"%PDF-1.4\nsynthetic handbook\n"
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()
    manifest_path = tmp_path / "manifest_dl.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "chunking": {"chunk_size_words": 256, "semantic_threshold": 0.65},
                "corpora": [
                    {
                        "corpus_id": "mini_dl",
                        "file": "mini_dl.sqlite",
                        "pdf_filename": "mini_dl.pdf",
                        "title": "Downloaded Protocol",
                        "url": "https://example.org/mini_dl.pdf",
                        "source_sha256": expected_sha,
                        "source_size_bytes": 1024,
                        "page_offset": 1,
                        "excluded_pdf_pages": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "guidelines_out"
    monkeypatch.setattr(guideline_index.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(
        guideline_index.urllib.request, "urlopen", lambda req, timeout=0: io.BytesIO(pdf_bytes)
    )
    monkeypatch.setattr(guideline_index, "make_embedder", lambda s: _FakeEmbedder())
    monkeypatch.setattr(guideline_index, "embed_text", lambda e, t: [1.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(
        guideline_index,
        "extract_pages",
        lambda pdf, extractor="auto", ocr=False: ((1, "Title cover"), (2, "Give ORS and zinc.")),
    )
    fake_chunker = _FakeChunker({"strategy": "SemanticChunker", "threshold": 0.65})
    monkeypatch.setattr(guideline_index, "build_chunker", lambda *a, **kw: fake_chunker)

    paths = guideline_index.ensure_guideline_indexes(
        Settings(guideline_dir=str(out_dir)), manifest_path=manifest_path
    )
    assert paths == (out_dir / "mini_dl.sqlite",)
    assert (out_dir / "mini_dl.sqlite").is_file()
    assert (out_dir / "mini_dl.CARD.md").is_file()


@pytest.mark.parametrize(
    ("corpus_entry", "error_pattern"),
    [
        (
            {
                "corpus_id": "no_sha",
                "file": "no_sha.sqlite",
                "pdf_filename": "no_sha.pdf",
                "title": "No Checksum",
                "url": "https://example.org/no_sha.pdf",
            },
            "source_sha256",
        ),
        (
            {
                "corpus_id": "escape",
                "file": "../escape.sqlite",
                "title": "Escape",
                "url": "https://example.org/escape.pdf",
                "source_sha256": "a" * 64,
            },
            "escapes guideline directory",
        ),
        (
            {
                "corpus_id": "abs_pdf",
                "file": "abs_pdf.sqlite",
                "pdf_filename": "/tmp/abs.pdf",
                "title": "Absolute PDF",
                "url": "https://example.org/abs.pdf",
                "source_sha256": "a" * 64,
            },
            "must be relative",
        ),
    ],
)
def test_ensure_guideline_indexes_rejects_unsafe_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corpus_entry: dict[str, Any],
    error_pattern: str,
) -> None:
    # Unsafe paths must be rejected whether or not [guidelines-build] is installed.
    monkeypatch.setattr(guideline_index.importlib.util, "find_spec", lambda name: None)
    manifest_path = tmp_path / "bad_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "chunking": {"chunk_size_words": 256, "semantic_threshold": 0.65},
                "corpora": [corpus_entry],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=error_pattern):
        guideline_index.ensure_guideline_indexes(
            Settings(guideline_dir=str(tmp_path / "out")), manifest_path=manifest_path
        )


def test_cli_download_skip_guidelines_and_missing_build_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from medgemma_edge import __main__ as cli
    from medgemma_edge import model

    seen: list[str] = []

    def record_ensure(settings: Settings) -> tuple[Path, ...]:
        del settings
        seen.append("called")
        return (tmp_path / "built.sqlite",)

    monkeypatch.setattr(model, "ensure_model", lambda s: "/cache/llm")
    monkeypatch.setattr(model, "ensure_embed_model", lambda s: "/cache/embedder")
    monkeypatch.setattr(guideline_index, "ensure_guideline_indexes", record_ensure)

    cli.main(["download", "--skip-guidelines"])
    out, _ = capsys.readouterr()
    assert seen == []
    assert out.split() == ["/cache/llm", "/cache/embedder"]

    cli.main(["download"])
    out, _ = capsys.readouterr()
    assert seen == ["called"]
    assert str(tmp_path / "built.sqlite") in out

    def missing_deps(settings: Settings) -> tuple[Path, ...]:
        del settings
        raise guideline_index.MissingBuildDepsError("install [guidelines-build]")

    monkeypatch.setattr(guideline_index, "ensure_guideline_indexes", missing_deps)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["download"])
    assert exit_info.value.code == 1
    _, err = capsys.readouterr()
    assert "guidelines-build" in err


# ---------------------------------------------------------------------------
# 4. Builder pipeline unit tests
# ---------------------------------------------------------------------------


def test_normalise_pdf_text() -> None:
    assert guideline_index.normalise_pdf_text("prophy-\nlaxis") == "prophylaxis"
    assert guideline_index.normalise_pdf_text("Give first dose\nof medicine") == (
        "Give first dose of medicine"
    )
    assert guideline_index.normalise_pdf_text("Paragraph one.\n\nParagraph two.") == (
        "Paragraph one.\n\nParagraph two."
    )
    assert guideline_index.normalise_pdf_text("a    b\t\tc") == "a b c"
    assert guideline_index.normalise_pdf_text("\x02Bullet\n¾¾ Arrow") == "• Bullet\n• Arrow"
    assert (
        guideline_index.normalise_pdf_text("clean\x07\x08\x1f text\n\t\r\x0c")
        == "clean text\n\t\r\x0c"
    )


def test_parse_and_format_pages() -> None:
    assert guideline_index.parse_pages("1-3, 7, 10-12") == frozenset({1, 2, 3, 7, 10, 11, 12})
    assert guideline_index.format_pages({1, 2, 3, 7, 10, 11, 12}) == "1-3,7,10-12"
    assert guideline_index.format_pages(frozenset()) == ""
    assert guideline_index.parse_pages(guideline_index.format_pages({1, 2, 5, 9, 10})) == (
        frozenset({1, 2, 5, 9, 10})
    )


@pytest.mark.parametrize("bad_spec", ["5-2", "abc", "0"])
def test_parse_pages_rejects_invalid_specs(bad_spec: str) -> None:
    with pytest.raises(ValueError):
        guideline_index.parse_pages(bad_spec)


def test_resolve_excluded_pages() -> None:
    assert guideline_index.resolve_excluded_pages({112, 113}, page_offset=12) == (
        frozenset(range(1, 13)) | {112, 113}
    )
    assert guideline_index.resolve_excluded_pages(
        {112}, page_offset=12, keep_front_matter=True
    ) == (frozenset({112}))


def test_build_flat_text_and_offset_to_page() -> None:
    pages = [(1, "front matter"), (2, "page two text"), (3, "page three text")]
    flat, starts = guideline_index.build_flat_text(pages, excluded_pages={1})
    assert "front matter" not in flat
    assert guideline_index.offset_to_page(0, starts) == 2
    assert guideline_index.offset_to_page(flat.index("page three"), starts) == 3
    assert guideline_index.offset_to_page(999999, starts) == 3


def test_split_oversized_chunks_preserves_words_and_page_offsets() -> None:
    page1 = " ".join(f"w{idx}" for idx in range(6))
    page2 = " ".join(f"p{idx}" for idx in range(6))
    flat = f"{page1}\n\n{page2}"
    starts = [(0, 10), (len(page1) + 2, 11)]
    raw = [guideline_index.RawChunk(text=flat, start_index=0, end_index=len(flat))]

    split = guideline_index.split_oversized_chunks(raw, max_words=6)
    assert len(split) == 2
    assert split[0].text.split() + split[1].text.split() == flat.split()
    assert guideline_index.offset_to_page(split[0].start_index, starts) == 10
    assert guideline_index.offset_to_page(split[1].start_index, starts) == 11
    assert flat[split[1].start_index : split[1].end_index] == split[1].text


def test_extract_evidence_grade() -> None:
    assert (
        guideline_index.extract_evidence_grade(
            "Offer therapy (Strong Recommendation, High-Quality Evidence)."
        )
        == "Strong Recommendation, High-Quality Evidence"
    )
    assert (
        guideline_index.extract_evidence_grade("Monitor annually (Consensus–Panel Expertise).")
        == "Consensus–Panel Expertise"
    )
    assert (
        guideline_index.extract_evidence_grade(
            "A (Strong Recommendation, High-Quality Evidence). "
            "B (Weak Recommendation, Low-Quality Evidence)."
        )
        == ""
    )
    assert guideline_index.extract_evidence_grade("Plain recommendation without grade.") == ""


def test_builder_reembed_overwrite_card_and_empty_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guideline_index, "make_embedder", lambda s: _FakeEmbedder())
    monkeypatch.setattr(guideline_index, "embed_text", lambda e, t: [0.5, 0.5, 0.5, 0.5])

    db_path = tmp_path / "mini.sqlite"
    with contextlib.closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(guideline_index.SCHEMA)
        db.execute("INSERT INTO corpus_meta VALUES ('mini','Mini','P',2024,'u','s','',0,0,0,'{}')")
        with pytest.raises(ValueError, match="no chunks to embed"):
            guideline_index.embed_all(db, Settings())

    metadata = guideline_index.CorpusMetadata(
        corpus_id="mini",
        title="Mini",
        publisher="Pub",
        year=2024,
        url="https://example.org/mini.pdf",
        scope="Test scope",
        license="Public Domain",
        page_offset=2,
    )
    with pytest.raises(ValueError, match="zero chunks"):
        guideline_index.write_pdf_index(db_path, [], metadata=metadata, settings=Settings())

    guideline_index.write_pdf_index(
        db_path, [(1, "first pass")], metadata=metadata, settings=Settings()
    )
    guideline_index.write_pdf_index(
        db_path,
        [
            guideline_index.AssembledChunk(
                chunk_index=0, pdf_page=1, text="second pass a", evidence_grade=""
            ),
            guideline_index.AssembledChunk(
                chunk_index=1,
                pdf_page=2,
                text="second pass b",
                evidence_grade="Strong Recommendation",
            ),
        ],
        metadata=metadata,
        chunker_config={"strategy": "SemanticChunker", "threshold": 0.7},
        settings=Settings(),
    )
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM corpus_meta").fetchone()[0] == 1
        assert db.execute("SELECT embedder_dim, chunk_count FROM corpus_meta").fetchone() == (4, 2)
        assert db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 2
        grades = [row[0] for row in db.execute("SELECT evidence_grade FROM chunks ORDER BY id")]
        assert grades == ["", "Strong Recommendation"]

    card = guideline_index.write_card(
        db_path,
        pdf_name="mini.pdf",
        metadata=metadata,
        excluded_pages={1, 2},
        keep_front_matter=False,
        chunk_count=2,
        chunker_config={"strategy": "SemanticChunker", "chunk_size": 512, "threshold": 0.7},
        embedder_model="repo/model.litertlm",
        embedder_dim=4,
    )
    card_text = card.read_text(encoding="utf-8")
    assert "# Guideline Index Card — mini" in card_text
    assert "--exclude-pages 1-2" in card_text
    assert "mini.pdf" in card_text

    adapter = guideline_index.ChonkieAdapter(_FakeChunker(), {"strategy": "SemanticChunker"})
    adapted = adapter.chunk("hello world")
    assert len(adapted) == 1 and adapted[0].text == "hello world"

    pytest.importorskip("pypdf")
    pdf = GUIDELINE_DIR.parent / "documents" / "health_card_1001.pdf"
    chunks = guideline_index.chunk_pdf(pdf, excluded=frozenset())
    assert len(chunks) == 1 and "Amara Osei" in chunks[0][1]

    # Confirm default LLM bundle constant stays cleanly importable alongside guideline tests.
    assert DEFAULT_MODEL_FILE.endswith(".litertlm")


def test_assemble_chunks_skips_blanks_and_attributes_pages() -> None:
    raw = [
        guideline_index.RawChunk(text="   \n\t ", start_index=0, end_index=5),
        guideline_index.RawChunk(
            text="Give zinc sulfate (Strong Recommendation, High-Quality Evidence).",
            start_index=6,
            end_index=71,
        ),
        guideline_index.RawChunk(text="Follow up in 2 days.", start_index=100, end_index=120),
    ]
    assembled = guideline_index.assemble_chunks(raw, page_starts=[(0, 3), (90, 4)])
    assert assembled == (
        guideline_index.AssembledChunk(
            chunk_index=0,
            pdf_page=3,
            text="Give zinc sulfate (Strong Recommendation, High-Quality Evidence).",
            evidence_grade="Strong Recommendation, High-Quality Evidence",
        ),
        guideline_index.AssembledChunk(
            chunk_index=1,
            pdf_page=4,
            text="Follow up in 2 days.",
            evidence_grade="",
        ),
    )


def test_extract_pages_routing_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "dummy.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")

    with pytest.raises(ValueError, match="Unsupported extractor"):
        guideline_index.extract_pages(pdf_path, extractor="invalid")

    monkeypatch.setattr(
        guideline_index, "_extract_pages_pdftotext", lambda p: ((1, "from pdftotext"),)
    )
    monkeypatch.setattr(guideline_index, "_extract_pages_pypdf", lambda p: ((1, "from pypdf"),))

    assert guideline_index.extract_pages(pdf_path, extractor="pdftotext") == (
        (1, "from pdftotext"),
    )
    assert guideline_index.extract_pages(pdf_path, extractor="pypdf") == ((1, "from pypdf"),)

    def _install_fake_docling(*, fail_convert: bool = False) -> None:
        modules: tuple[tuple[str, types.ModuleType], ...] = (
            ("docling", types.ModuleType("docling")),
            ("docling.datamodel", types.ModuleType("docling.datamodel")),
            ("docling.datamodel.base_models", _FakeDoclingBaseModelsModule()),
            ("docling.datamodel.pipeline_options", _FakeDoclingPipelineOptionsModule()),
            (
                "docling.document_converter",
                _FakeDoclingDocumentConverterModule(fail_convert=fail_convert),
            ),
        )
        for name, mod in modules:
            monkeypatch.setitem(sys.modules, name, mod)

    _install_fake_docling()
    monkeypatch.setattr(
        guideline_index, "_docling_markdown_pages", lambda doc: ((1, "from docling"),)
    )
    assert guideline_index.extract_pages(pdf_path, extractor="docling") == ((1, "from docling"),)
    assert guideline_index.extract_pages(pdf_path, extractor="auto") == ((1, "from docling"),)

    # Explicit docling propagates errors; auto falls back docling -> pdftotext -> pypdf.
    _install_fake_docling(fail_convert=True)
    with pytest.raises(RuntimeError, match="docling parse error"):
        guideline_index.extract_pages(pdf_path, extractor="docling")
    assert guideline_index.extract_pages(pdf_path, extractor="auto") == ((1, "from pdftotext"),)

    def _missing_pdftotext(path: Path) -> tuple[tuple[int, str], ...]:
        del path
        raise FileNotFoundError("pdftotext not found")

    monkeypatch.setattr(guideline_index, "_extract_pages_pdftotext", _missing_pdftotext)
    assert guideline_index.extract_pages(pdf_path, extractor="auto") == ((1, "from pypdf"),)

    # Confirm SubprocessError also falls back to pypdf under auto.
    def _broken_pdftotext(path: Path) -> tuple[tuple[int, str], ...]:
        del path
        raise subprocess.SubprocessError("pdftotext failed")

    monkeypatch.setattr(guideline_index, "_extract_pages_pdftotext", _broken_pdftotext)
    assert guideline_index.extract_pages(pdf_path, extractor="auto") == ((1, "from pypdf"),)


def test_build_index_from_pdf_paths_and_empty_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_pdf = tmp_path / "missing.pdf"
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        guideline_index.build_index_from_pdf(
            missing_pdf,
            tmp_path / "out.sqlite",
            metadata=guideline_index.CorpusMetadata(corpus_id="m", title="Missing"),
            settings=Settings(),
        )

    sample_pdf = tmp_path / "sample.pdf"
    sample_pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(guideline_index, "embed_text", lambda e, t: [0.25, 0.25, 0.25, 0.25])

    # Empty extraction guard under semantic path.
    monkeypatch.setattr(guideline_index, "extract_pages", lambda *a, **kw: ((1, "   "),))
    with pytest.raises(ValueError, match="no text extracted"):
        guideline_index.build_index_from_pdf(
            sample_pdf,
            tmp_path / "empty.sqlite",
            metadata=guideline_index.CorpusMetadata(corpus_id="empty", title="Empty"),
            settings=Settings(),
            embedder=_FakeEmbedder(),
        )

    # Simple chunker path without writing card.
    monkeypatch.setattr(
        guideline_index, "chunk_pdf", lambda *a, **kw: ((1, "Simple protocol text"),)
    )
    simple_db = tmp_path / "simple.sqlite"
    guideline_index.build_index_from_pdf(
        sample_pdf,
        simple_db,
        metadata=guideline_index.CorpusMetadata(corpus_id="simple", title="Simple"),
        settings=Settings(),
        options=guideline_index.BuildOptions(simple_chunker=True, include_card=False),
        embedder=_FakeEmbedder(),
    )
    assert simple_db.is_file()
    assert not (tmp_path / "simple.CARD.md").exists()

    # Semantic chunker path writing index + sibling card.
    monkeypatch.setattr(
        guideline_index,
        "extract_pages",
        lambda *a, **kw: ((1, "Cover"), (2, "Give ORT for dehydration.")),
    )
    fake_chunker = _FakeChunker({"strategy": "SemanticChunker", "threshold": 0.7})
    monkeypatch.setattr(guideline_index, "build_chunker", lambda *a, **kw: fake_chunker)
    semantic_db = tmp_path / "semantic.sqlite"
    guideline_index.build_index_from_pdf(
        sample_pdf,
        semantic_db,
        metadata=guideline_index.CorpusMetadata(corpus_id="sem", title="Semantic", page_offset=1),
        settings=Settings(),
        options=guideline_index.BuildOptions(include_card=True),
        embedder=_FakeEmbedder(),
    )
    assert semantic_db.is_file()
    assert (tmp_path / "semantic.CARD.md").is_file()


# ---------------------------------------------------------------------------
# 5. Optional structural verification when the local cache index exists
# ---------------------------------------------------------------------------


def _local_asha_db() -> Path:
    return Path(guideline_index.resolve_guideline_dir(Settings.from_env()), "asha_hbyc.sqlite")


@pytest.mark.skipif(
    not _local_asha_db().is_file(),
    reason="local asha_hbyc.sqlite not built yet; run `python -m medgemma_edge download`",
)
def test_local_asha_index_structural_invariants() -> None:
    db_path = _local_asha_db()
    with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("SELECT version FROM schema_version").fetchone() == (1,)
        corpus_id, offset, meta_count, dim, chunker_cfg = db.execute(
            "SELECT corpus_id, page_offset, chunk_count, embedder_dim, chunker_config "
            "FROM corpus_meta"
        ).fetchone()
        assert corpus_id == "asha_hbyc"
        assert offset == 12
        assert dim == 768
        assert meta_count >= 200
        assert json.loads(chunker_cfg).get("strategy") == "SemanticChunker"
        assert db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == meta_count
        rows = db.execute(
            "SELECT chunk_index, pdf_page, text FROM chunks ORDER BY chunk_index"
        ).fetchall()

    excluded = set(range(1, 13)) | set(range(112, 117))
    prev_page = 0
    for idx, (chunk_index, pdf_page, text) in enumerate(rows):
        assert chunk_index == idx
        assert pdf_page not in excluded
        assert pdf_page >= prev_page
        prev_page = pdf_page
        assert len(text.split()) <= 512, f"chunk {chunk_index} exceeds 512 words"
        assert not _CONTROL_CHAR_RE.search(text), f"control char in chunk {chunk_index}"
        assert "¾¾" not in text, f"unnormalised Wingdings bullet in chunk {chunk_index}"

    p54_text = "\n".join(text for _, pdf_page, text in rows if pdf_page - offset == 54)
    assert "Severe Pneumonia or Very Severe Disease" in p54_text
    assert "\n| Chest indrawing Fast breathing" not in p54_text
