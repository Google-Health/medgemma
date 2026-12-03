# Scripts

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->
<!-- disableFinding(LINE_OVER_80) -->

> [!CAUTION]
> **Educational starting points, not a complete or verified solution.** This
> codebase shows software techniques for narrow technical problems. The code is
> not production-grade nor validated for clinical use. To use the code, you need
> to set up your runtime environment, adapt it to your programming language (it
> is written in Python), and run it against your own instance of HAI-DEF models
> that you have separately fine-tuned, localized, and evaluated according to
> your requirements. The code in this repository is licensed under Apache 2.0,
> while use of MedGemma or other HAI-DEF model weights remains governed by the
> [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
> and
> [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).
> See the [full disclaimer](../README.md#disclaimer).

Command-line helpers for the local guideline index used by `search_guidelines`
(see [`recipes/guideline_lookup.md`](../recipes/guideline_lookup.md)). Run them
from `edge_care/`.

| File | What it does |
|---|---|
| [`build_guideline_index.py`](build_guideline_index.py) | Builds, rebuilds or re-embeds a local SQLite index (wraps `medgemma_edge.guideline_index`) |
| [`eval_guideline_rag.py`](eval_guideline_rag.py) | Measures retrieval (and, with `--end-to-end`, the model's grounded answers) on the configured document |
| [`benchmark_questions.json`](benchmark_questions.json) | 60 questions written for this repository (50 in scope, 10 out of scope) with target printed pages; no document text or answers |

## Build or re-embed an index

```bash
# Download, check SHA-256, and index each document in data/guidelines/MANIFEST.json:
python scripts/build_guideline_index.py --download

# Re-embed an existing index in place, for example after changing the embedder
# (no PDF and no [guidelines-build] extra needed):
python scripts/build_guideline_index.py --reembed ~/.cache/medgemma_edge/guidelines/asha_hbyc.sqlite

# Index your own PDF (needs pip install -e ".[guidelines-build]"):
python scripts/build_guideline_index.py --pdf my_guideline.pdf \
    --corpus-id my_corpus --title "My Guideline" --page-offset 0 \
    --out ~/.cache/medgemma_edge/guidelines/my_corpus.sqlite
```

- Indexes go to `~/.cache/medgemma_edge/guidelines/` (or `EDGE_GUIDELINE_DIR`),
  each with a `.CARD.md` summary of its source and the command that rebuilds
  it. `search_guidelines` also reads `*.sqlite` files placed in
  `data/guidelines/`.
- Text extraction tries Docling, then the `pdftotext` program if it is
  installed, then `pypdf` (`--extractor` picks one). Docling OCR is off unless
  you pass `--ocr`.
- `python scripts/build_guideline_index.py --help` lists the chunking and
  metadata flags.

## Evaluate retrieval

```bash
python scripts/eval_guideline_rag.py --retrieval-only                     # embedder only
python scripts/eval_guideline_rag.py --end-to-end --out /tmp/eval_rag.json # also runs the LLM across the benchmark questions
```

Both need the index (`python -m medgemma_edge download` or `./install.sh`).
