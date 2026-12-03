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

"""Build, verify, download, and re-embed offline clinical guideline indexes.

Clinical handbooks (such as the NHSRC/MoHFW ASHA HBYC handbook listed in
``data/guidelines/MANIFEST.json``) are NOT committed to the repository. Instead,
setup downloads the upstream PDF, verifies its SHA-256 digest, builds a local
SQLite vector index in ``~/.cache/medgemma_edge/guidelines`` (or
``EDGE_GUIDELINE_DIR``) using Docling + ``chonkie.SemanticChunker`` + LiteRT-LM
EmbeddingGemma 2, and records a sibling ``.CARD.md`` build summary.

Importing this module stays lightweight when the optional ``[guidelines-build]``
extra is not installed; heavy build dependencies are imported lazily inside the
extraction and chunking paths.
"""

from __future__ import annotations

import bisect
import contextlib
import hashlib
import importlib.util
import json
import logging
import re
import sqlite3
import struct
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from medgemma_edge.config import Settings
from medgemma_edge.model import embed_text, make_embedder

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

RESET_SCHEMA = (
    "DROP TABLE IF EXISTS embeddings;\n"
    "DROP TABLE IF EXISTS chunks;\n"
    "DROP TABLE IF EXISTS corpus_meta;\n"
    "DROP TABLE IF EXISTS schema_version;\n"
)

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);\n"
    "CREATE TABLE IF NOT EXISTS corpus_meta ("
    "corpus_id TEXT NOT NULL, title TEXT NOT NULL, "
    "publisher TEXT NOT NULL, year INTEGER NOT NULL, url TEXT NOT NULL, scope TEXT NOT NULL, "
    "embedder_model TEXT NOT NULL, embedder_dim INTEGER NOT NULL, chunk_count INTEGER NOT NULL, "
    "page_offset INTEGER NOT NULL, chunker_config TEXT NOT NULL DEFAULT '{}');\n"
    "CREATE TABLE IF NOT EXISTS chunks ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, corpus_id TEXT NOT NULL, "
    "chunk_index INTEGER NOT NULL, pdf_page INTEGER NOT NULL, text TEXT NOT NULL, "
    "evidence_grade TEXT NOT NULL DEFAULT '');\n"
    "CREATE TABLE IF NOT EXISTS embeddings ("
    "chunk_id INTEGER NOT NULL REFERENCES chunks(id), vector BLOB NOT NULL);\n"
)

CHUNK_WORDS = 512
DEFAULT_SEMANTIC_THRESHOLD = 0.70
SIMILARITY_WINDOW = 3
MIN_SENTENCES_PER_CHUNK = 3
MIN_CHARACTERS_PER_SENTENCE = 40
# "\n\n" is essential: borderless multi-page tables and figure blocks often lack sentence
# punctuation, so without a paragraph delimiter the chunker treats the whole run as one
# sentence and silently bypasses chunk_size.
SEMANTIC_DELIMITERS = ("\n\n", ". ", ".\n", "! ", "!\n", "? ", "?\n")

# EmbeddingGemma is instruction-tuned: SemanticChunker compares consecutive sentence windows
# against each other, which is the symmetric sentence-similarity task rather than the
# asymmetric search query/document task used at retrieval time.
SENTENCE_SIMILARITY_PREFIX = "task: sentence similarity | query: "
DEFAULT_EMBED_DIM = 768

PDFTOTEXT_TIMEOUT_S = 300
DOWNLOAD_TIMEOUT_S = 120.0
DEFAULT_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
DOWNLOAD_USER_AGENT = (
    "medgemma-edge/0.1 "
    "(+https://github.com/Google-Health/medgemma/tree/main/cookbook)"
)
VALID_EXTRACTORS = frozenset({"auto", "docling", "pdftotext", "pypdf"})

DEFAULT_GUIDELINE_CACHE_DIR = Path.home() / ".cache" / "medgemma_edge" / "guidelines"
REPO_GUIDELINE_DIR = Path(__file__).resolve().parents[2] / "data" / "guidelines"
DEFAULT_MANIFEST_PATH = REPO_GUIDELINE_DIR / "MANIFEST.json"

# PDF text normalisation patterns.
# Join words hyphenated across line breaks: "prophy-\nlaxis" -> "prophylaxis".
_RE_DEHYPHENATE = re.compile(r"(\w)-\n[ \t]*(\w)")
# A newline followed by lowercase or "(" is soft line wrapping, not a new sentence or table row.
_RE_UNWRAP = re.compile(r"(?<=[^\n])\n(?=[ \t]*[a-z(])")
# Collapse runs of spaces/tabs left behind by column padding.
_RE_SPACES = re.compile(r"[ \t]{2,}")
# Strip non-printable control characters that PDF extractors may pass through directly.
# \t, \n, \r, and \x0c (form feed, page separator) are deliberately kept.
_RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")

# Docling shifts the final bullet ("Chest indrawing") of Row 1 in Table 9 (printed p. 54) onto the
# start of Row 2 ("Fast breathing | Pneumonia | ..."). This pattern restores it to Row 1 cleanly.
_RE_TABLE_9_SHIFTED_ROW = re.compile(
    r"(?P<row1_prefix>\|\s*Presence of any general danger sign[^\n]*?\bor)[ \t]*"
    r"(?P<row1_rest>\|\s*Severe Pneumonia or Very Severe Disease\s*\|[^\n]*\n)"
    r"(?P<row2_prefix>\|\s*)Chest indrawing[ \t·•,;-]*(?P<row2_rest>Fast breathing\b)"
)

# Evidence-grade parenthetical patterns taken from clinical guideline bodies (e.g. NHLBI/GRADE).
# The tail uses [^()] rather than [^)] so an unclosed parenthetical split across a page boundary
# cannot swallow hundreds of intervening characters.
_RE_EVIDENCE_GRADE = re.compile(
    r"\((?:"
    r"(?:strong|weak|moderate|conditional)\s+(?:recommendation|strength)"
    r"|(?:high|moderate|low|very\s+low)[-–—\s]quality\s+evidence"
    r"|consensus[-–—\s]+(?:panel\s+expertise|panel\s+expert\s+opinion|adapted)"
    r")[^()]{0,160}\)",
    re.IGNORECASE,
)

ChunkConfigValue = str | int | float


class EmbeddingResult(Protocol):
    """Result object returned by ``Embedder.compute_embedding``."""

    @property
    def embedding(self) -> Sequence[float]:
        """Float vector produced by the embedding model."""


class Embedder(Protocol):
    """Structural interface satisfied by LiteRT-LM ``EmbeddingEngine``."""

    def compute_embedding(self, text: str, options: Any = None) -> EmbeddingResult:
        """Compute an embedding vector for ``text``."""


class ChunkLike(Protocol):
    """Minimal slice returned by a text chunker."""

    @property
    def text(self) -> str:
        """Text payload of the chunk slice."""

    @property
    def start_index(self) -> int:
        """Zero-based starting offset into the input string."""

    @property
    def end_index(self) -> int:
        """Zero-based exclusive ending offset into the input string."""


class TextChunker(Protocol):
    """Structural interface for text chunkers returning offset-tracked slices."""

    def chunk(self, text: str) -> Sequence[ChunkLike]:
        """Split ``text`` into ordered ``ChunkLike`` slices."""


class MissingBuildDepsError(RuntimeError):
    """Guideline indexing requires optional ``[guidelines-build]`` packages."""


@dataclass(frozen=True)
class RawChunk:
    """Representation of a single semantic text chunk before page attribution.

    Attributes:
        text: Chunk text sliced from the normalised flat document string.
        start_index: Starting character offset into the flat document string.
        end_index: Ending character offset (exclusive) into the flat document string.
    """

    text: str
    start_index: int
    end_index: int


@dataclass(frozen=True)
class AssembledChunk:
    """Chunk payload ready for SQLite insertion and embedding.

    Attributes:
        chunk_index: 0-based sequential index of the chunk within its corpus.
        pdf_page: 1-based starting PDF page number attributed to the chunk.
        text: Cleaned chunk text stripped of leading/trailing whitespace.
        evidence_grade: Unique published recommendation grade, or ``""`` when absent/mixed.
    """

    chunk_index: int
    pdf_page: int
    text: str
    evidence_grade: str = ""


@dataclass(frozen=True)
class CorpusMetadata:
    """Descriptive metadata stored in SQLite ``corpus_meta`` and sibling ``.CARD.md``.

    Attributes:
        corpus_id: Short unique identifier for the guideline corpus.
        title: Human-readable guideline document title.
        publisher: Issuing body or organisation name.
        year: Publication year, or ``0`` if unspecified.
        url: Upstream HTTPS download URL for the source PDF.
        scope: Summary of clinical topics covered by the corpus.
        license: License notice recorded in the sibling ``.CARD.md`` file.
        page_offset: Offset subtracted from ``pdf_page`` to yield ``printed_page``.
    """

    corpus_id: str
    title: str
    publisher: str = ""
    year: int = 0
    url: str = ""
    scope: str = ""
    license: str = ""
    page_offset: int = 0


@dataclass(frozen=True)
class BuildOptions:
    """Configuration controlling PDF extraction, exclusion, chunking, and card emission.

    Attributes:
        excluded_pages: Explicit 1-based PDF page numbers to omit before chunking.
        keep_front_matter: When ``True``, retains front-matter pages ``1..page_offset``.
        chunk_size: Maximum words permitted per indexed chunk.
        semantic_threshold: Cosine boundary threshold passed to ``SemanticChunker``.
        extractor: PDF extractor backend (``"auto"``, ``"docling"``, ``"pdftotext"``, or
            ``"pypdf"``).
        ocr: Enables Docling OCR for scanned PDFs when ``True``.
        simple_chunker: Uses lightweight ``pypdf`` paragraph splitting instead of Docling +
            ``SemanticChunker`` when ``True``.
        include_card: Writes a sibling ``.CARD.md`` summary beside the SQLite file when ``True``.
    """

    excluded_pages: AbstractSet[int] = frozenset()
    keep_front_matter: bool = False
    chunk_size: int = CHUNK_WORDS
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD
    extractor: str = "auto"
    ocr: bool = False
    simple_chunker: bool = False
    include_card: bool = True


@dataclass(frozen=True)
class ChunkingSpec:
    """Default chunking parameters parsed from ``MANIFEST.json``.

    Attributes:
        chunk_size_words: Maximum words per chunk.
        semantic_threshold: Cosine boundary threshold for semantic splitting.
    """

    chunk_size_words: int = CHUNK_WORDS
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD


@dataclass(frozen=True)
class CorpusSpec:
    """One declarative corpus entry parsed from ``MANIFEST.json``.

    Attributes:
        metadata: Bibliographic and page-offset metadata for the corpus.
        file: Relative target SQLite filename under the guideline cache directory.
        pdf_filename: Relative target PDF filename under the guideline cache directory.
        source_sha256: Expected lowercase SHA-256 hex digest of the upstream PDF.
        source_size_bytes: Optional maximum download byte budget, or ``None`` for default limit.
        excluded_pdf_pages: 1-based PDF page numbers to omit during local indexing.
    """

    metadata: CorpusMetadata
    file: str
    pdf_filename: str
    source_sha256: str
    source_size_bytes: int | None = None
    excluded_pdf_pages: frozenset[int] = frozenset()


@dataclass(frozen=True)
class GuidelineManifest:
    """Parsed declarative setup manifest listing local guideline corpora.

    Attributes:
        schema_version: Integer manifest schema version.
        chunking: Shared chunking hyperparameters applied across manifest corpora.
        corpora: Ordered tuple of corpus setup specifications.
    """

    schema_version: int
    chunking: ChunkingSpec
    corpora: tuple[CorpusSpec, ...]


def resolve_guideline_dir(settings: Settings | None = None) -> Path:
    """Return the active writable guideline cache directory for ``settings``.

    Args:
        settings: Optional runtime configuration. When ``None`` or when
            ``settings.guideline_dir`` is unset, falls back to ``DEFAULT_GUIDELINE_CACHE_DIR``.

    Returns:
        Expanded ``Path`` to the local guideline cache directory.
    """
    if settings is not None and settings.guideline_dir:
        return Path(settings.guideline_dir).expanduser()
    return DEFAULT_GUIDELINE_CACHE_DIR


def load_manifest(manifest_path: Path | None = None) -> GuidelineManifest:
    """Load and parse the declarative guideline ``MANIFEST.json``.

    Args:
        manifest_path: Optional override path to a manifest JSON file. When ``None``, loads
            ``DEFAULT_MANIFEST_PATH``.

    Returns:
        Parsed :class:`GuidelineManifest` dataclass.

    Raises:
        ValueError: If the manifest lacks a ``corpora`` list or has invalid corpus types.
    """
    path = manifest_path or DEFAULT_MANIFEST_PATH
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    raw_corpora = data.get("corpora")
    if not isinstance(raw_corpora, list):
        raise ValueError(f"Invalid guideline manifest at {path}: missing 'corpora' list")

    raw_chunking = data.get("chunking")
    chunking_map = raw_chunking if isinstance(raw_chunking, Mapping) else {}
    chunking = ChunkingSpec(
        chunk_size_words=int(chunking_map.get("chunk_size_words", CHUNK_WORDS)),
        semantic_threshold=float(
            chunking_map.get("semantic_threshold", DEFAULT_SEMANTIC_THRESHOLD)
        ),
    )

    corpora: list[CorpusSpec] = []
    for entry in raw_corpora:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Invalid corpus entry in {path}: expected mapping")
        corpus_id = str(entry["corpus_id"])
        raw_size = entry.get("source_size_bytes")
        metadata = CorpusMetadata(
            corpus_id=corpus_id,
            title=str(entry["title"]),
            publisher=str(entry.get("publisher", "")),
            year=int(entry.get("year", 0)),
            url=str(entry.get("url", "")),
            scope=str(entry.get("scope", "")),
            license=str(entry.get("license", "")),
            page_offset=int(entry.get("page_offset", 0)),
        )
        corpora.append(
            CorpusSpec(
                metadata=metadata,
                file=str(entry["file"]),
                pdf_filename=str(entry.get("pdf_filename") or f"{corpus_id}.pdf"),
                source_sha256=str(entry.get("source_sha256", "")).strip(),
                source_size_bytes=int(raw_size) if raw_size is not None else None,
                excluded_pdf_pages=frozenset(
                    int(page_num) for page_num in entry.get("excluded_pdf_pages", ())
                ),
            )
        )

    return GuidelineManifest(
        schema_version=int(data.get("schema_version", 1)),
        chunking=chunking,
        corpora=tuple(corpora),
    )


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_verify_pdf(
    url: str,
    dest_path: Path,
    expected_sha256: str = "",
    *,
    timeout_s: float = DOWNLOAD_TIMEOUT_S,
    max_bytes: int | None = DEFAULT_MAX_DOWNLOAD_BYTES,
) -> Path:
    """Download ``url`` to ``dest_path`` atomically and verify its SHA-256 digest.

    Reuses ``dest_path`` without network traffic when it already exists and matches
    ``expected_sha256``. Removes stale or mismatched temporary files on failure.

    Args:
        url: HTTPS URL of the upstream guideline PDF.
        dest_path: Local target file path where the verified PDF will be saved.
        expected_sha256: Expected lowercase SHA-256 hex digest. When empty, skips checksum
            matching on cached files and downloaded payloads.
        timeout_s: Network socket timeout in seconds passed to ``urllib.request.urlopen``.
        max_bytes: Maximum allowed download size in bytes. When ``None``, disables the streaming
            size cap.

    Returns:
        Path to the verified local PDF file (``dest_path``).

    Raises:
        ValueError: If ``url`` is not HTTPS, exceeds ``max_bytes``, or fails SHA-256 verification.
    """
    if urllib.parse.urlparse(url).scheme.lower() != "https":
        raise ValueError(f"Unsupported URL scheme for {url!r}; only 'https' URLs are allowed")

    expected = expected_sha256.strip().lower()
    if dest_path.is_file():
        actual = sha256_file(dest_path)
        if not expected or actual == expected:
            logger.info("Using cached guideline PDF %s (SHA-256 verified)", dest_path)
            return dest_path
        logger.warning(
            "Cached PDF %s has SHA-256 %s (expected %s); re-downloading.",
            dest_path,
            actual,
            expected,
        )
        dest_path.unlink()

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": DOWNLOAD_USER_AGENT})
    tmp_path: Path | None = None
    hasher = hashlib.sha256()
    total_bytes = 0
    try:
        logger.info("Downloading guideline PDF from %s ...", url)
        with (
            urllib.request.urlopen(req, timeout=timeout_s) as response,
            tempfile.NamedTemporaryFile(
                dir=dest_path.parent,
                prefix=f".{dest_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file,
        ):
            tmp_path = Path(tmp_file.name)
            while chunk := response.read(1024 * 1024):
                total_bytes += len(chunk)
                if max_bytes is not None and total_bytes > max_bytes:
                    raise ValueError(
                        f"Download from {url} exceeded max_bytes limit ({max_bytes} bytes)"
                    )
                hasher.update(chunk)
                tmp_file.write(chunk)
        actual = hasher.hexdigest()
        if expected and actual != expected:
            raise ValueError(f"SHA-256 mismatch for {url}: got {actual}, expected {expected}")
        tmp_path.replace(dest_path)
        logger.info(
            "Saved verified guideline PDF to %s (%d bytes)", dest_path, dest_path.stat().st_size
        )
        return dest_path
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def normalise_pdf_text(text: str) -> str:
    """Repair line-wrapping and glyph artifacts introduced by PDF text extraction.

    Maps custom PDF bullet glyphs (``\\x02`` STX control glyphs and ``¾¾`` Wingdings arrows
    used in Indian MoHFW/NHSRC InDesign PDFs) to real bullets, strips remaining non-printable
    control characters, de-hyphenates words broken across lines, unwraps mid-sentence line breaks,
    and collapses layout space padding.
    """
    text = text.replace("\x02", "• ")
    text = text.replace("¾¾", "• ")
    text = _RE_CONTROL_CHARS.sub("", text)
    text = _RE_DEHYPHENATE.sub(r"\1\2", text)
    text = _RE_UNWRAP.sub(" ", text)
    text = _RE_SPACES.sub(" ", text)
    return text


def repair_table_9_p54(text: str) -> str:
    """Restore ``Chest indrawing`` to Row 1 of ASHA HBYC Table 9 (printed p. 54).

    Docling shifts the trailing bullet ``Chest indrawing`` from Row 1 (``Severe Pneumonia or
    Very Severe Disease``) onto the start of Row 2 (``Fast breathing | Pneumonia``). Guarded on
    both the table heading and status label, and idempotent across repeated calls.
    """
    if "Table 9" not in text or "Severe Pneumonia or Very Severe Disease" not in text:
        return text
    repaired, count = _RE_TABLE_9_SHIFTED_ROW.subn(
        r"\g<row1_prefix> · Chest indrawing \g<row1_rest>\g<row2_prefix>\g<row2_rest>",
        text,
        count=1,
    )
    if count:
        logger.info("Applied Table 9 (p. 54) row repair for Severe Pneumonia classification.")
    return repaired


def repair_extracted_tables(text: str) -> str:
    """Apply corpus-independent post-extraction structural table repairs to one page."""
    return repair_table_9_p54(text)


def parse_pages(spec: str) -> frozenset[int]:
    """Parse a comma-separated page specification into 1-based page numbers.

    Args:
        spec: Page specification string such as ``"1-3,7"`` or empty string.

    Returns:
        Frozen set of 1-based integer page numbers.

    Raises:
        ValueError: If any token is non-numeric, less than ``1``, or an inverted range.
    """
    pages: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, _, end_str = part.partition("-")
            try:
                start, end = int(start_str.strip()), int(end_str.strip())
            except ValueError as err:
                raise ValueError(f"Invalid page range {part!r}; expected 'start-end'.") from err
            if start < 1 or start > end:
                raise ValueError(f"Invalid or inverted page range {part!r}: {start}..{end}.")
            pages.update(range(start, end + 1))
        else:
            try:
                page = int(part)
            except ValueError as err:
                raise ValueError(f"Invalid page number {part!r}.") from err
            if page < 1:
                raise ValueError(f"Page number must be >= 1, got {page}.")
            pages.add(page)
    return frozenset(pages)


def format_pages(pages: AbstractSet[int]) -> str:
    """Render a set of page numbers as a compact range spec (e.g. ``"1-12,112-116"``)."""
    if not pages:
        return ""
    runs: list[tuple[int, int]] = []
    for page in sorted(pages):
        if runs and page == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], page)
        else:
            runs.append((page, page))
    return ",".join(str(start) if start == end else f"{start}-{end}" for start, end in runs)


def resolve_excluded_pages(
    explicit: AbstractSet[int],
    page_offset: int,
    *,
    keep_front_matter: bool = False,
) -> frozenset[int]:
    """Combine explicitly excluded pages with automatic front-matter exclusion."""
    excluded = set(explicit)
    if not keep_front_matter and page_offset > 0:
        front_matter = set(range(1, page_offset + 1))
        added = front_matter - excluded
        if added:
            logger.info(
                "Excluding %d front-matter pages (1-%d); pass --keep-front-matter to index them.",
                len(added),
                page_offset,
            )
        excluded |= front_matter
    return frozenset(excluded)


def build_flat_text(
    page_texts: Sequence[tuple[int, str]],
    excluded_pages: AbstractSet[int] | None = None,
    *,
    normalise: bool = True,
) -> tuple[str, Sequence[tuple[int, int]]]:
    """Join page texts into one string and record a char-offset to ``pdf_page`` lookup table.

    Args:
        page_texts: Ordered sequence of ``(pdf_page, text)`` pairs.
        excluded_pages: Optional set of 1-based PDF page numbers to omit. When ``None``, indexes
            all pages in ``page_texts``.
        normalise: When ``True``, applies ``normalise_pdf_text()`` before table repair.

    Returns:
        Tuple of ``(flat_text, page_starts)`` mapping starting char offsets to ``pdf_page``.
    """
    excluded = excluded_pages or frozenset()
    parts: list[str] = []
    page_starts: list[tuple[int, int]] = []
    offset = 0
    separator = "\n\n"

    for pdf_page, raw_text in page_texts:
        if pdf_page in excluded:
            continue
        text = normalise_pdf_text(raw_text) if normalise else raw_text
        text = repair_extracted_tables(text)
        if text.strip():
            page_starts.append((offset, pdf_page))
            parts.append(text)
            offset += len(text) + len(separator)

    return separator.join(parts), tuple(page_starts)


def offset_to_page(char_offset: int, page_starts: Sequence[tuple[int, int]]) -> int:
    """Binary-search ``page_starts`` to find the ``pdf_page`` containing ``char_offset``."""
    if not page_starts:
        return 1
    offsets = [start for start, _ in page_starts]
    idx = bisect.bisect_right(offsets, char_offset) - 1
    idx = max(0, min(idx, len(page_starts) - 1))
    return page_starts[idx][1]


def split_oversized_chunks(
    raw_chunks: Sequence[RawChunk],
    max_words: int,
) -> Sequence[RawChunk]:
    """Split chunks exceeding ``max_words`` on whitespace boundaries, keeping char offsets."""
    out: list[RawChunk] = []
    for chunk in raw_chunks:
        words = chunk.text.split()
        if len(words) <= max_words:
            out.append(chunk)
            continue

        logger.warning(
            "Chunk at offset %d has %d words (> %d); splitting.",
            chunk.start_index,
            len(words),
            max_words,
        )
        cursor = 0
        taken = 0
        text = chunk.text
        while taken < len(words):
            piece_words = words[taken : taken + max_words]
            piece_start = text.find(piece_words[0], cursor)
            if piece_start == -1:
                piece_start = cursor
            end = piece_start
            for word in piece_words:
                found = text.find(word, end)
                if found == -1:
                    end = len(text)
                    break
                end = found + len(word)
            out.append(
                RawChunk(
                    text=text[piece_start:end],
                    start_index=chunk.start_index + piece_start,
                    end_index=chunk.start_index + end,
                )
            )
            cursor = end
            taken += len(piece_words)
    return tuple(out)


def extract_evidence_grade(text: str) -> str:
    """Return the unique published recommendation evidence grade in ``text``, or ``""``."""
    grades = {" ".join(match[1:-1].split()) for match in _RE_EVIDENCE_GRADE.findall(text)}
    return grades.pop() if len(grades) == 1 else ""


def assemble_chunks(
    raw_chunks: Sequence[RawChunk],
    page_starts: Sequence[tuple[int, int]],
) -> Sequence[AssembledChunk]:
    """Convert :class:`RawChunk` entries into :class:`AssembledChunk` records."""
    result: list[AssembledChunk] = []
    for chunk in raw_chunks:
        cleaned = chunk.text.strip()
        if not cleaned:
            continue
        result.append(
            AssembledChunk(
                chunk_index=len(result),
                pdf_page=offset_to_page(chunk.start_index, page_starts),
                text=cleaned,
                evidence_grade=extract_evidence_grade(cleaned),
            )
        )
    return tuple(result)


def _docling_markdown_pages(document: Any) -> tuple[tuple[int, str], ...]:
    """Export one compact Markdown string per page from a converted Docling v2 document."""
    pages: list[tuple[int, str]] = []
    for page_no in sorted(document.pages.keys()):
        try:
            text = document.export_to_markdown(
                page_no=page_no,
                image_placeholder="",
                compact_tables=True,
                escape_html=False,
                escape_underscores=False,
            )
        except TypeError:
            try:
                text = document.export_to_markdown(page_range=(page_no, page_no))
            except TypeError:
                text = document.export_to_markdown() if page_no == 1 else ""
        pages.append((int(page_no), text))
    return tuple(pages)


def _extract_pages_pdftotext(pdf_path: Path) -> tuple[tuple[int, str], ...]:
    """Extract per-page text using the system ``pdftotext`` binary."""
    result = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        capture_output=True,
        timeout=PDFTOTEXT_TIMEOUT_S,
        check=False,
    )
    if result.returncode != 0:
        result = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            capture_output=True,
            timeout=PDFTOTEXT_TIMEOUT_S,
            check=True,
        )
    text = result.stdout.decode("utf-8", errors="replace")
    parts = text.split("\x0c")
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    pages = tuple((index + 1, part) for index, part in enumerate(parts))
    logger.info("pdftotext extracted %d pages from %s", len(pages), pdf_path.name)
    return pages


def _extract_pages_pypdf(pdf_path: Path) -> tuple[tuple[int, str], ...]:
    """Extract per-page text using ``pypdf`` as a pure-Python fallback."""
    from pypdf import PdfReader

    pages = tuple(
        (number, page.extract_text() or "")
        for number, page in enumerate(PdfReader(str(pdf_path)).pages, start=1)
    )
    logger.info("pypdf extracted %d pages from %s", len(pages), pdf_path.name)
    return pages


def _extract_pages_docling(pdf_path: Path, *, ocr: bool) -> tuple[tuple[int, str], ...]:
    """Extract per-page Markdown from ``pdf_path`` using Docling."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions(do_ocr=ocr, do_table_structure=True)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    document = converter.convert(str(pdf_path)).document
    pages = _docling_markdown_pages(document)
    logger.info("docling extracted %d pages from %s", len(pages), pdf_path.name)
    return pages


def extract_pages(
    pdf_path: Path,
    *,
    extractor: str = "auto",
    ocr: bool = False,
) -> Sequence[tuple[int, str]]:
    """Extract ``(pdf_page, text)`` pairs from ``pdf_path``.

    Args:
        pdf_path: Source PDF file to parse.
        extractor: Backend selection (``"auto"``, ``"docling"``, ``"pdftotext"``, or
            ``"pypdf"``). Under ``"auto"``, tries ``docling``, then ``pdftotext``, then ``pypdf``.
        ocr: Enables Docling OCR on scanned pages when ``True``.

    Returns:
        Ordered sequence of ``(pdf_page, extracted_text)`` pairs.

    Raises:
        ValueError: If ``extractor`` is not one of ``VALID_EXTRACTORS``.
    """
    if extractor not in VALID_EXTRACTORS:
        choices = ", ".join(sorted(VALID_EXTRACTORS))
        raise ValueError(f"Unsupported extractor {extractor!r}; expected one of: {choices}")

    match extractor:
        case "pdftotext":
            return _extract_pages_pdftotext(pdf_path)
        case "pypdf":
            return _extract_pages_pypdf(pdf_path)
        case "docling":
            return _extract_pages_docling(pdf_path, ocr=ocr)
        case "auto":
            try:
                return _extract_pages_docling(pdf_path, ocr=ocr)
            except ImportError:
                logger.warning(
                    "docling not installed; falling back to pdftotext/pypdf. "
                    "Install with: pip install -e '.[guidelines-build]'"
                )
            except (OSError, RuntimeError, ValueError, TypeError):
                logger.warning("docling failed; falling back to pdftotext/pypdf", exc_info=True)

            try:
                return _extract_pages_pdftotext(pdf_path)
            except (FileNotFoundError, subprocess.SubprocessError):
                logger.warning("pdftotext unavailable; falling back to pypdf", exc_info=True)
                return _extract_pages_pypdf(pdf_path)
    raise AssertionError(f"Unreachable extractor: {extractor!r}")


def chunk_pdf(
    pdf: Path,
    excluded: AbstractSet[int],
    *,
    max_words: int = CHUNK_WORDS,
) -> Sequence[tuple[int, str]]:
    """Lightweight paragraph splitter using ``pypdf`` (fallback for ``--simple-chunker``)."""
    chunks: list[tuple[int, str]] = []
    for number, raw_text in _extract_pages_pypdf(pdf):
        if number in excluded:
            continue
        cleaned = repair_extracted_tables(normalise_pdf_text(raw_text))
        words: list[str] = []
        for paragraph in re.split(r"\n\s*\n", cleaned):
            paragraph_words = paragraph.split()
            if words and len(words) + len(paragraph_words) > max_words:
                chunks.append((number, " ".join(words)))
                words = []
            words.extend(paragraph_words)
        while len(words) > max_words:
            chunks.append((number, " ".join(words[:max_words])))
            words = words[max_words:]
        if words:
            chunks.append((number, " ".join(words)))
    return tuple(chunks)


class LiteRTChonkieEmbeddings:
    """Adapts a LiteRT-LM ``EmbeddingEngine`` to chonkie's ``BaseEmbeddings`` interface."""

    def __init__(self, embedder: Embedder, *, dim: int = DEFAULT_EMBED_DIM) -> None:
        """Initializes the adapter around an already-loaded LiteRT-LM embedder.

        Args:
            embedder: Pre-loaded ``EmbeddingEngine`` instance.
            dim: Expected output vector dimension before the first embedding call updates it.
        """
        self._embedder = embedder
        self._dim = dim

    def embed(self, text: str) -> Any:
        """Compute a float32 vector for a single sentence window."""
        import numpy as np

        vector = np.asarray(
            embed_text(self._embedder, SENTENCE_SIMILARITY_PREFIX + text),
            dtype=np.float32,
        )
        if vector.size:
            self._dim = int(vector.size)
        return vector

    @property
    def dimension(self) -> int:
        """Output embedding dimensionality."""
        return self._dim

    def get_tokenizer(self) -> str:
        """Return chonkie's built-in word tokenizer identifier."""
        return "word"


class ChonkieAdapter:
    """Wraps a ``chonkie.SemanticChunker`` to produce :class:`RawChunk` instances."""

    def __init__(self, chunker: TextChunker, config: Mapping[str, ChunkConfigValue]) -> None:
        """Initializes the adapter.

        Args:
            chunker: Semantic or custom chunker implementing ``chunk(text)``.
            config: Hyperparameter mapping recorded in ``corpus_meta.chunker_config``.
        """
        self._chunker = chunker
        self._config = dict(config)

    @property
    def config(self) -> Mapping[str, ChunkConfigValue]:
        """Read-only dictionary of chunker parameters recorded in ``corpus_meta``."""
        return MappingProxyType(self._config)

    def chunk(self, text: str) -> Sequence[RawChunk]:
        """Run semantic chunking over ``text``."""
        return tuple(
            RawChunk(
                text=slice_item.text,
                start_index=slice_item.start_index,
                end_index=slice_item.end_index,
            )
            for slice_item in self._chunker.chunk(text)
        )


def build_chunker(
    embedder: Embedder,
    settings: Settings,
    *,
    chunk_size: int = CHUNK_WORDS,
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
) -> ChonkieAdapter:
    """Instantiate ``chonkie.SemanticChunker`` backed by the LiteRT-LM embedder.

    Args:
        embedder: Pre-loaded ``EmbeddingEngine`` used to score adjacent sentence windows.
        settings: Runtime configuration providing the embedder identifier recorded in config.
        chunk_size: Maximum words per chunk.
        semantic_threshold: Cosine similarity threshold for placing chunk boundaries.

    Returns:
        Configured :class:`ChonkieAdapter` wrapping ``SemanticChunker``.

    Raises:
        MissingBuildDepsError: If ``chonkie[semantic]`` is not installed.
    """
    try:
        from chonkie import SemanticChunker
        from chonkie.embeddings.base import BaseEmbeddings
    except ImportError as exc:
        raise MissingBuildDepsError(
            "chonkie[semantic] is not installed; run: pip install -e '.[guidelines-build]'"
        ) from exc

    class _BoundLiteRTEmbeddings(LiteRTChonkieEmbeddings, BaseEmbeddings):
        """Binds ``LiteRTChonkieEmbeddings`` to lazy ``BaseEmbeddings`` when installed."""

    embeddings = _BoundLiteRTEmbeddings(embedder)
    chunker = SemanticChunker(
        embedding_model=embeddings,
        threshold=semantic_threshold,
        chunk_size=chunk_size,
        similarity_window=SIMILARITY_WINDOW,
        min_sentences_per_chunk=MIN_SENTENCES_PER_CHUNK,
        min_characters_per_sentence=MIN_CHARACTERS_PER_SENTENCE,
        delim=list(SEMANTIC_DELIMITERS),
        include_delim="prev",
    )
    embed_id = f"{settings.embed_model_repo}/{settings.embed_model_file}"
    config: dict[str, ChunkConfigValue] = {
        "strategy": "SemanticChunker",
        "threshold": semantic_threshold,
        "chunk_size": chunk_size,
        "similarity_window": SIMILARITY_WINDOW,
        "min_sentences_per_chunk": MIN_SENTENCES_PER_CHUNK,
        "min_characters_per_sentence": MIN_CHARACTERS_PER_SENTENCE,
        "embed_model": embed_id,
    }
    logger.info(
        "SemanticChunker initialised (threshold=%.2f, chunk_size=%d, model=%s)",
        semantic_threshold,
        chunk_size,
        embed_id,
    )
    return ChonkieAdapter(chunker, config)


def embed_all(
    db: sqlite3.Connection,
    settings: Settings,
    *,
    embedder: Embedder | None = None,
) -> None:
    """Replace the ``embeddings`` table with vectors from the configured EmbeddingGemma bundle.

    Args:
        db: Open SQLite connection to a guideline index containing ``corpus_meta`` and ``chunks``.
        settings: Runtime configuration identifying the active embedding model bundle.
        embedder: Optional pre-loaded ``EmbeddingEngine``. When ``None``, loads the embedder
            from ``settings`` via ``make_embedder(settings)``.

    Raises:
        ValueError: If ``chunks`` is empty.
    """
    rows = db.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
    if not rows:
        raise ValueError("guideline database has no chunks to embed")
    title = db.execute("SELECT title FROM corpus_meta").fetchone()[0]
    active_embedder: Embedder = embedder if embedder is not None else make_embedder(settings)
    started = time.perf_counter()
    db.execute("DELETE FROM embeddings")
    vector_dim = 0
    for done, (chunk_id, text) in enumerate(rows, start=1):
        vector = embed_text(active_embedder, f"title: {title} | text: {text}")
        vector_dim = len(vector)
        db.execute(
            "INSERT INTO embeddings VALUES (?, ?)",
            (chunk_id, struct.pack(f"<{vector_dim}f", *vector)),
        )
        if done % 50 == 0 or done == len(rows):
            logger.info(
                "Embedded %d/%d chunks (%.0fs)", done, len(rows), time.perf_counter() - started
            )
    db.execute(
        "UPDATE corpus_meta SET embedder_model = ?, embedder_dim = ?, chunk_count = ?",
        (f"{settings.embed_model_repo}/{settings.embed_model_file}", vector_dim, len(rows)),
    )
    db.commit()


def _prepare_chunk_rows(
    corpus_id: str,
    chunks: Sequence[tuple[int, str] | AssembledChunk],
) -> tuple[tuple[str, int, int, str, str], ...]:
    """Normalize input chunks into SQLite insert tuples."""
    rows: list[tuple[str, int, int, str, str]] = []
    for index, entry in enumerate(chunks):
        if isinstance(entry, AssembledChunk):
            rows.append(
                (corpus_id, entry.chunk_index, entry.pdf_page, entry.text, entry.evidence_grade)
            )
        else:
            page, text = entry
            rows.append((corpus_id, index, int(page), str(text), extract_evidence_grade(str(text))))
    return tuple(rows)


def write_pdf_index(
    out_path: Path,
    chunks: Sequence[tuple[int, str] | AssembledChunk],
    *,
    metadata: CorpusMetadata,
    chunker_config: Mapping[str, ChunkConfigValue] | None = None,
    settings: Settings,
    embedder: Embedder | None = None,
) -> None:
    """Create (or atomically overwrite) ``out_path`` from ``chunks`` and embed its chunks.

    Args:
        out_path: Destination SQLite index path.
        chunks: Non-empty sequence of ``(pdf_page, text)`` tuples or :class:`AssembledChunk`.
        metadata: Bibliographic and page-offset metadata written into ``corpus_meta``.
        chunker_config: Optional chunker hyperparameter mapping saved as JSON. When ``None``,
            defaults to ``{"chunk_words": CHUNK_WORDS}``.
        settings: Runtime configuration identifying the embedding bundle.
        embedder: Optional pre-loaded ``EmbeddingEngine``. When ``None``, ``embed_all()`` loads
            one via ``make_embedder(settings)``.

    Raises:
        ValueError: If ``chunks`` is empty.
    """
    if not chunks:
        raise ValueError("cannot build a guideline index from zero chunks")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(
        dict(chunker_config) if chunker_config else {"chunk_words": CHUNK_WORDS}
    )
    rows = _prepare_chunk_rows(metadata.corpus_id, chunks)

    with tempfile.NamedTemporaryFile(
        dir=out_path.parent,
        prefix=f".{out_path.stem}.",
        suffix=".sqlite.tmp",
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        with contextlib.closing(sqlite3.connect(tmp_path)) as db, db:
            db.executescript(RESET_SCHEMA + SCHEMA)
            db.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,))
            db.execute(
                "INSERT INTO corpus_meta VALUES (?, ?, ?, ?, ?, ?, '', 0, ?, ?, ?)",
                (
                    metadata.corpus_id,
                    metadata.title,
                    metadata.publisher,
                    metadata.year,
                    metadata.url,
                    metadata.scope,
                    len(rows),
                    metadata.page_offset,
                    config_json,
                ),
            )
            db.executemany(
                "INSERT INTO chunks (corpus_id, chunk_index, pdf_page, text, evidence_grade) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            embed_all(db, settings, embedder=embedder)
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _format_rebuild_command(
    *,
    out_path: Path,
    pdf_name: str,
    metadata: CorpusMetadata,
    license_text: str,
    exclude_spec: str,
    keep_front_matter: bool,
    chunker_config: Mapping[str, ChunkConfigValue],
) -> tuple[str, ...]:
    """Render reproducible CLI rebuild command lines for ``.CARD.md``."""
    cmd_lines = [
        f"python scripts/build_guideline_index.py --pdf {pdf_name} \\",
        f"    --corpus-id {metadata.corpus_id} \\",
        f'    --title "{metadata.title}" \\',
        f'    --publisher "{metadata.publisher}" \\',
        f"    --year {metadata.year} \\",
        f'    --url "{metadata.url}" \\',
        f'    --scope "{metadata.scope}" \\',
        f'    --license "{license_text}" \\',
        f"    --page-offset {metadata.page_offset} \\",
    ]
    if exclude_spec:
        cmd_lines.append(f"    --exclude-pages {exclude_spec} \\")
    if keep_front_matter:
        cmd_lines.append("    --keep-front-matter \\")
    if (chunk_size := chunker_config.get("chunk_size")) is not None:
        cmd_lines.append(f"    --chunk-size {chunk_size} \\")
    if (threshold := chunker_config.get("threshold")) is not None:
        cmd_lines.append(f"    --semantic-threshold {threshold} \\")
    cmd_lines.append(f"    --out ~/.cache/medgemma_edge/guidelines/{out_path.name}")
    return tuple(cmd_lines)


def write_card(
    out_path: Path,
    *,
    pdf_name: str,
    metadata: CorpusMetadata,
    excluded_pages: AbstractSet[int],
    keep_front_matter: bool,
    chunk_count: int,
    chunker_config: Mapping[str, ChunkConfigValue],
    embedder_model: str,
    embedder_dim: int,
) -> Path:
    """Write a sibling ``<out_path>.CARD.md`` build summary and rebuild command.

    Args:
        out_path: Built SQLite index path (card is written alongside with ``.CARD.md`` suffix).
        pdf_name: Source PDF filename shown in the rebuild command.
        metadata: Bibliographic and page-offset metadata for the corpus.
        excluded_pages: 1-based PDF page numbers omitted from indexing.
        keep_front_matter: Whether front-matter pages ``1..page_offset`` were retained.
        chunk_count: Total indexed chunks written to SQLite.
        chunker_config: Chunker hyperparameter mapping serialized into the card table.
        embedder_model: Identifier of the embedding bundle used to compute vectors.
        embedder_dim: Vector dimension stored in SQLite.

    Returns:
        Path to the written Markdown card file.
    """
    card_path = out_path.with_suffix(".CARD.md")
    exclude_spec = format_pages(excluded_pages)
    license_text = metadata.license or (
        f"Refer to the source document at {metadata.url} for the applicable license "
        "terms before redistributing this artifact or any derived work."
    )
    cmd_lines = _format_rebuild_command(
        out_path=out_path,
        pdf_name=pdf_name,
        metadata=metadata,
        license_text=license_text,
        exclude_spec=exclude_spec,
        keep_front_matter=keep_front_matter,
        chunker_config=chunker_config,
    )
    lines = [
        f"# Guideline Index Card — {metadata.corpus_id}",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **Corpus ID** | `{metadata.corpus_id}` |",
        f"| **Title** | {metadata.title} |",
        f"| **Publisher** | {metadata.publisher} |",
        f"| **Year** | {metadata.year} |",
        f"| **URL** | {metadata.url} |",
        f"| **Scope** | {metadata.scope} |",
        f"| **Page offset** | {metadata.page_offset} "
        f"(printed page = PDF page − {metadata.page_offset}) |",
        f"| **Chunk count** | {chunk_count} |",
        f"| **Embedder model** | `{embedder_model}` ({embedder_dim}-d) |",
        f"| **Excluded PDF pages** | {exclude_spec or 'none'} |",
        f"| **Chunker config** | `{json.dumps(dict(chunker_config))}` |",
        "",
        "## License",
        "",
        license_text,
        "",
        "## Re-embed or rebuild",
        "",
        "To re-embed this local index with the configured on-device embedder "
        "(no source PDF needed):",
        "",
        "```bash",
        "python scripts/build_guideline_index.py \\",
        f"    --reembed ~/.cache/medgemma_edge/guidelines/{out_path.name}",
        "```",
        "",
        'To rebuild from the source PDF (requires `pip install -e ".[guidelines-build]"`):',
        "",
        "```bash",
        *cmd_lines,
        "```",
        "",
    ]
    card_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Written card: %s", card_path)
    return card_path


def _require_build_deps(extractor: str = "auto") -> None:
    """Fail fast with installation instructions if ``[guidelines-build]`` packages are missing."""
    missing: list[str] = []
    if importlib.util.find_spec("chonkie") is None:
        missing.append("chonkie[semantic]")
    if extractor in ("auto", "docling") and importlib.util.find_spec("docling") is None:
        missing.append("docling")
    if missing:
        joined = ", ".join(missing)
        raise MissingBuildDepsError(
            f"Building local clinical guideline indexes requires [guidelines-build] ({joined}).\n"
            "Install with: pip install -e '.[guidelines-build]'\n"
            "Then re-run: python -m medgemma_edge download\n"
            "(Or pass --skip-guidelines to download models only.)"
        )


def _inspect_index_status(db_path: Path, expected_embedder: str) -> str:
    """Return ``'valid'``, ``'reembed'``, or ``'missing'`` for an existing SQLite index."""
    if not db_path.is_file():
        return "missing"
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            row = conn.execute("SELECT embedder_model FROM corpus_meta LIMIT 1").fetchone()
            if row is None:
                return "missing"
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            emb_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    except sqlite3.Error:
        return "missing"
    if chunk_count <= 0:
        return "missing"
    if row[0] == expected_embedder and emb_count == chunk_count:
        return "valid"
    return "reembed"


def _resolve_confined_path(base_dir: Path, raw_name: str, label: str) -> Path:
    """Resolve ``raw_name`` beneath ``base_dir``, rejecting empty or escaping paths."""
    cleaned = raw_name.strip()
    if not cleaned:
        raise ValueError(f"Manifest entry is missing required {label}")
    candidate = Path(cleaned)
    if candidate.is_absolute():
        raise ValueError(f"Manifest {label} {raw_name!r} must be relative, not absolute")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate).resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ValueError(f"Manifest {label} {raw_name!r} escapes guideline directory {base_dir}")
    return resolved_target


def _chunk_extracted_pdf(
    pdf_path: Path,
    *,
    resolved_excluded: AbstractSet[int],
    options: BuildOptions,
    settings: Settings,
    embedder: Embedder | None,
) -> tuple[Sequence[tuple[int, str] | AssembledChunk], Mapping[str, ChunkConfigValue], Embedder]:
    """Run extraction, cleaning, and chunking using either the simple or semantic pipeline."""
    if options.simple_chunker:
        simple_chunks = chunk_pdf(pdf_path, resolved_excluded, max_words=options.chunk_size)
        if not simple_chunks:
            raise ValueError(f"no text chunks extracted from {pdf_path}")
        chunker_config: Mapping[str, ChunkConfigValue] = {
            "strategy": "simple_paragraph",
            "chunk_words": options.chunk_size,
        }
        active_embedder: Embedder = embedder if embedder is not None else make_embedder(settings)
        return simple_chunks, chunker_config, active_embedder

    page_texts = extract_pages(pdf_path, extractor=options.extractor, ocr=options.ocr)
    flat_text, page_starts = build_flat_text(page_texts, excluded_pages=resolved_excluded)
    if not flat_text.strip():
        raise ValueError(f"no text extracted from {pdf_path}")
    active_embedder = embedder if embedder is not None else make_embedder(settings)
    chunker = build_chunker(
        active_embedder,
        settings,
        chunk_size=options.chunk_size,
        semantic_threshold=options.semantic_threshold,
    )
    raw_chunks = chunker.chunk(flat_text)
    bounded_chunks = split_oversized_chunks(raw_chunks, max_words=options.chunk_size)
    chunks_to_write = assemble_chunks(bounded_chunks, page_starts)
    if not chunks_to_write:
        raise ValueError(f"no text chunks produced from {pdf_path}")
    return chunks_to_write, chunker.config, active_embedder


def build_index_from_pdf(
    pdf_path: Path,
    out_path: Path,
    *,
    metadata: CorpusMetadata,
    settings: Settings,
    options: BuildOptions | None = None,
    embedder: Embedder | None = None,
) -> Path:
    """Extract, normalise, repair tables, chunk, embed, and write ``out_path`` from a PDF.

    Args:
        pdf_path: Source PDF file to extract and index.
        out_path: Output SQLite index file path.
        metadata: Corpus metadata stored in SQLite and emitted in ``.CARD.md``.
        settings: Runtime configuration identifying the embedding bundle.
        options: Optional build options controlling page exclusion, extractor, chunker, and card
            output. When ``None``, uses ``BuildOptions()`` defaults.
        embedder: Optional pre-loaded ``EmbeddingEngine``. When ``None``, loads one via
            ``make_embedder(settings)`` after extraction succeeds.

    Returns:
        Path to the written SQLite index file (``out_path``).

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        ValueError: If no extractable text or chunks are produced.
    """
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    effective_options = options if options is not None else BuildOptions()
    resolved_excluded = resolve_excluded_pages(
        effective_options.excluded_pages,
        metadata.page_offset,
        keep_front_matter=effective_options.keep_front_matter,
    )
    chunks_to_write, chunker_config, active_embedder = _chunk_extracted_pdf(
        pdf_path,
        resolved_excluded=resolved_excluded,
        options=effective_options,
        settings=settings,
        embedder=embedder,
    )
    logger.info("Indexed %d chunks from %s", len(chunks_to_write), pdf_path.name)
    write_pdf_index(
        out_path,
        chunks_to_write,
        metadata=metadata,
        chunker_config=chunker_config,
        settings=settings,
        embedder=active_embedder,
    )
    if effective_options.include_card:
        with contextlib.closing(sqlite3.connect(out_path)) as db:
            embedder_model, embedder_dim = db.execute(
                "SELECT embedder_model, embedder_dim FROM corpus_meta"
            ).fetchone()
        write_card(
            out_path,
            pdf_name=pdf_path.name,
            metadata=metadata,
            excluded_pages=resolved_excluded,
            keep_front_matter=effective_options.keep_front_matter,
            chunk_count=len(chunks_to_write),
            chunker_config=chunker_config,
            embedder_model=embedder_model,
            embedder_dim=embedder_dim,
        )
    return out_path


def _ensure_corpus_index(
    corpus: CorpusSpec,
    *,
    target_dir: Path,
    expected_embedder: str,
    chunking: ChunkingSpec,
    settings: Settings,
    get_embedder: Callable[[], Embedder],
    extractor: str,
    ocr: bool,
    no_card: bool,
) -> Path:
    """Validate, re-embed, or download and build a single manifest corpus entry."""
    db_path = _resolve_confined_path(target_dir, corpus.file, "file")
    status = _inspect_index_status(db_path, expected_embedder)
    if status == "valid":
        logger.info("Guideline index up to date: %s", db_path)
        return db_path

    if status == "reembed":
        logger.info("Re-embedding existing chunks in %s for %s", db_path, expected_embedder)
        with contextlib.closing(sqlite3.connect(db_path)) as db, db:
            embed_all(db, settings, embedder=get_embedder())
        return db_path

    if not corpus.source_sha256:
        raise ValueError(
            f"Manifest entry {corpus.metadata.corpus_id!r} is missing required "
            "'source_sha256' checksum"
        )
    _require_build_deps(extractor=extractor)
    pdf_dest = _resolve_confined_path(target_dir, corpus.pdf_filename, "pdf_filename")
    max_bytes = (
        corpus.source_size_bytes
        if corpus.source_size_bytes is not None
        else DEFAULT_MAX_DOWNLOAD_BYTES
    )
    pdf_path = download_and_verify_pdf(
        corpus.metadata.url,
        pdf_dest,
        corpus.source_sha256,
        max_bytes=max_bytes,
    )
    build_index_from_pdf(
        pdf_path,
        db_path,
        metadata=corpus.metadata,
        settings=settings,
        options=BuildOptions(
            excluded_pages=corpus.excluded_pdf_pages,
            chunk_size=chunking.chunk_size_words,
            semantic_threshold=chunking.semantic_threshold,
            extractor=extractor,
            ocr=ocr,
            include_card=not no_card,
        ),
    )
    return db_path


def ensure_guideline_indexes(
    settings: Settings | None = None,
    *,
    manifest_path: Path | None = None,
    out_dir: Path | None = None,
    extractor: str = "auto",
    ocr: bool = False,
    no_card: bool = False,
) -> Sequence[Path]:
    """Download, check SHA-256, and locally build the guideline corpora in ``MANIFEST.json``.

    Args:
        settings: Optional runtime configuration. When ``None``, loads ``Settings.from_env()``.
        manifest_path: Optional override path to a manifest JSON file. When ``None``, uses
            ``DEFAULT_MANIFEST_PATH``.
        out_dir: Optional output directory override. When ``None``, resolves via
            ``resolve_guideline_dir(settings)``.
        extractor: PDF extractor backend passed to ``build_index_from_pdf()``.
        ocr: Enable Docling OCR when building from PDFs.
        no_card: When ``True``, skips writing sibling ``.CARD.md`` files.

    Returns:
        Sequence of paths to the verified or built SQLite guideline index files.

    Raises:
        MissingBuildDepsError: If ``[guidelines-build]`` packages are missing when building.
        ValueError: If a manifest entry has an invalid relative path or misses ``source_sha256``.
    """
    cfg = settings if settings is not None else Settings.from_env()
    target_dir = out_dir or resolve_guideline_dir(cfg)
    manifest = load_manifest(manifest_path)
    expected_embedder = f"{cfg.embed_model_repo}/{cfg.embed_model_file}"

    embedder_cache: Embedder | None = None

    def _get_embedder() -> Embedder:
        nonlocal embedder_cache
        if embedder_cache is None:
            embedder_cache = make_embedder(cfg)
        return embedder_cache

    return tuple(
        _ensure_corpus_index(
            corpus,
            target_dir=target_dir,
            expected_embedder=expected_embedder,
            chunking=manifest.chunking,
            settings=cfg,
            get_embedder=_get_embedder,
            extractor=extractor,
            ocr=ocr,
            no_card=no_card,
        )
        for corpus in manifest.corpora
    )
