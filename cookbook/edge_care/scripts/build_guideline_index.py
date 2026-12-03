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

"""CLI wrapper to download, build, or re-embed local clinical guideline indexes.

Three modes, sharing ``medgemma_edge.guideline_index``:

  # Download, SHA-256 verify, and build all manifest corpora into the local cache:
  python scripts/build_guideline_index.py --download

  # Re-embed a local SQLite index in place (no PDF or [guidelines-build] extra needed):
  python scripts/build_guideline_index.py \\
      --reembed ~/.cache/medgemma_edge/guidelines/asha_hbyc.sqlite

  # Build a custom index from a local PDF (needs: pip install -e ".[guidelines-build]"):
  python scripts/build_guideline_index.py --pdf my_guideline.pdf \\
      --corpus-id my_corpus --title "My Clinical Guideline" --out my_corpus.sqlite
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from medgemma_edge import guideline_index
from medgemma_edge.config import Settings


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for guideline index management."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download, verify SHA-256, and build all corpora in data/guidelines/MANIFEST.json",
    )
    parser.add_argument("--reembed", type=Path, help="existing index to re-embed in place")
    parser.add_argument("--pdf", type=Path, help="source PDF for a new index")
    parser.add_argument(
        "--out",
        type=Path,
        help="output SQLite file (with --pdf) or cache directory override (with --download)",
    )
    for field_name in ("corpus-id", "title", "publisher", "url", "scope", "license"):
        parser.add_argument(f"--{field_name}", default="")
    parser.add_argument("--year", type=int, default=0)
    parser.add_argument(
        "--page-offset", type=int, default=0, help="printed page = pdf page - offset"
    )
    parser.add_argument("--exclude-pages", default="", help="PDF pages to skip, e.g. 1-12,112-116")
    parser.add_argument(
        "--keep-front-matter",
        action="store_true",
        help="index front-matter pages 1..page_offset (excluded by default)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=guideline_index.CHUNK_WORDS,
        help="max words per chunk (default: 512)",
    )
    parser.add_argument(
        "--semantic-threshold",
        type=float,
        default=guideline_index.DEFAULT_SEMANTIC_THRESHOLD,
        help="cosine similarity boundary threshold for SemanticChunker (default: 0.70)",
    )
    parser.add_argument(
        "--extractor",
        choices=("auto", "docling", "pdftotext", "pypdf"),
        default="auto",
        help="PDF extractor backend (default: auto = docling -> pdftotext -> pypdf)",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="enable Docling OCR for scanned/image-only PDFs (off by default)",
    )
    parser.add_argument(
        "--simple-chunker",
        action="store_true",
        help="use lightweight pypdf paragraph splitting instead of SemanticChunker",
    )
    parser.add_argument(
        "--no-card",
        action="store_true",
        help="skip writing the sibling .CARD.md index summary file",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    return parser


def _dispatch(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    settings: Settings,
) -> None:
    """Execute the requested download, re-embed, or PDF build action."""
    if args.download:
        for built_path in guideline_index.ensure_guideline_indexes(
            settings,
            out_dir=args.out,
            extractor=args.extractor,
            ocr=args.ocr,
            no_card=args.no_card,
        ):
            print(built_path)
        return

    if args.reembed:
        with contextlib.closing(sqlite3.connect(args.reembed)) as db, db:
            guideline_index.embed_all(db, settings)
        return

    if not (args.pdf and args.out and args.corpus_id and args.title):
        parser.error(
            "use --download, --reembed FILE, or --pdf FILE --out FILE --corpus-id ID --title TITLE"
        )

    metadata = guideline_index.CorpusMetadata(
        corpus_id=args.corpus_id,
        title=args.title,
        publisher=args.publisher,
        year=args.year,
        url=args.url,
        scope=args.scope,
        license=args.license,
        page_offset=args.page_offset,
    )
    options = guideline_index.BuildOptions(
        excluded_pages=guideline_index.parse_pages(args.exclude_pages),
        keep_front_matter=args.keep_front_matter,
        chunk_size=args.chunk_size,
        semantic_threshold=args.semantic_threshold,
        extractor=args.extractor,
        ocr=args.ocr,
        simple_chunker=args.simple_chunker,
        include_card=not args.no_card,
    )
    guideline_index.build_index_from_pdf(
        args.pdf,
        args.out,
        metadata=metadata,
        settings=settings,
        options=options,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and download, build, or re-embed a local guideline index.

    Args:
        argv: Optional sequence of CLI flags. When ``None``, ``argparse`` reads ``sys.argv[1:]``.
    """
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    _dispatch(args, parser, Settings.from_env())


if __name__ == "__main__":
    main()
