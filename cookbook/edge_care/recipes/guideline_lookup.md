# Recipe: Local guideline retrieval with page citations and abstention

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

**Problem.** Retrieve information from a long reference document without
network access and without fine-tuning: fetch matching passages from a local
index, prompt the model to cite excerpts with their page numbers, and prompt it
to abstain when no indexed passage matches rather than answering from memory.
Changing the document means rebuilding the index, not retraining the model.

**How the reference does it.**

- **Index build (once, at setup).**
  [`guideline_index.py`](../src/medgemma_edge/guideline_index.py) downloads the
  PDF listed in [`data/guidelines/MANIFEST.json`](../data/guidelines/MANIFEST.json),
  checks its SHA-256 digest, extracts the text with Docling, splits it with
  `chonkie.SemanticChunker`, embeds each chunk with EmbeddingGemma 2 on
  LiteRT-LM (768-d), and writes a SQLite file to the local cache
  (`~/.cache/medgemma_edge/guidelines/`, or `EDGE_GUIDELINE_DIR`).
- **Query (per call, on the device).** `search_guidelines` in
  [`tools/guidelines.py`](../src/medgemma_edge/tools/guidelines.py) embeds the
  query in-process (~0.09 s on CPU), scores indexed passages by dot product in
  pure Python, drops passages below `ABSTAIN_THRESHOLD = 0.74`, and returns up
  to five passages with their printed page numbers and same-page context.
- **Diagrams:** [`docs/architecture.md`](../docs/architecture.md#guideline-rag-architecture).

The configured document is the *Handbook for ASHA on Home Based Care for Young
Child* (NHSRC and Child Health Division, Ministry of Health and Family Welfare,
Government of India, 2018). Setup downloads it from the publisher and builds
the index on your machine (terms in [`NOTICES`](../NOTICES)). Front matter (PDF
pages 1-12) and the blank closing pages (PDF pages 112-116) are left out, and
`printed_page = pdf_page - 12`. You can index any other PDF the same way; see
[Build your own index](#build-your-own-index).

**Needs.** The local index, built by `./install.sh` (or
`pip install -e ".[guidelines-build]"`, then `python -m medgemma_edge download`).
Queries run offline.

## Example 1: a table on printed page 53

```bash
python -m medgemma_edge ask "ASHA handbook: what are the age-specific breath count cut-offs for identifying fast breathing in children?" --verbose
```

Sample tool call and response shape (passage text elided):

```json
// search_guidelines(corpus="asha_hbyc", query="age-specific breath count cut-offs for fast breathing in children")
{
  "query": "age-specific breath count cut-offs for fast breathing in children",
  "results": [
    {
      "corpus_id": "asha_hbyc",
      "title": "Handbook for ASHA on Home Based Care for Young Child (2018)",
      "printed_page": 53,
      "pdf_page": 65,
      "score": 0.827,
      "text": "<excerpt from indexed text for printed page 53>"
    }
  ],
  "note": null,
  "disclaimer": "Research use only; not validated for clinical decisions."
}
```

In this pattern, the model is prompted to cite the returned excerpt, attach
`(p.53)` to cited points, and append the disclaimer line; actual model wording
can vary and has not been reviewed for accuracy.

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

## Example 2: a table on printed page 36

```bash
python -m medgemma_edge ask "ASHA handbook: what haemoglobin levels define mild, moderate, and severe anaemia in children 6-59 months?" --verbose
```

```json
// search_guidelines(corpus="asha_hbyc", query="haemoglobin levels mild moderate severe anaemia children 6-59 months")
{
  "query": "haemoglobin levels mild moderate severe anaemia children 6-59 months",
  "results": [
    {
      "corpus_id": "asha_hbyc",
      "title": "Handbook for ASHA on Home Based Care for Young Child (2018)",
      "printed_page": 36,
      "pdf_page": 48,
      "score": 0.851,
      "text": "<excerpt from indexed Table 4 text for printed page 36>"
    }
  ],
  "note": null,
  "disclaimer": "Research use only; not validated for clinical decisions."
}
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

## Abstention

```bash
python -m medgemma_edge ask "According to the ASHA handbook, how do you interpret an HPLC haemoglobin report showing Hb S 75.5% and sickle cell anaemia?" --verbose
python -m medgemma_edge ask "According to the ASHA handbook, what is the best pizza topping in Rome?"
```

- For a topic the document does not cover, when no indexed passage clears
  `ABSTAIN_THRESHOLD`, the tool returns `results: []` with
  `"note": "No matching passage; do not answer from memory."`, prompting the
  model to state that the document has no matching passage.
- For an unrelated question, the model may refuse before or after calling the
  tool; in either case, the prompt instructs it to abstain rather than answer
  from memory.

## Build your own index

[`scripts/build_guideline_index.py`](../scripts/build_guideline_index.py) drives
`medgemma_edge.guideline_index` (see [`scripts/`](../scripts/README.md));
`repair_table_9_p54()` in [`guideline_index.py`](../src/medgemma_edge/guideline_index.py)
fixes one known PDF table-extraction row shift (Table 9, printed page 54) while
the index is built:

```bash
# Download, check SHA-256, and index each document in MANIFEST.json:
python scripts/build_guideline_index.py --download

# Re-embed an existing index in place (no PDF and no [guidelines-build] extra needed):
python scripts/build_guideline_index.py --reembed ~/.cache/medgemma_edge/guidelines/asha_hbyc.sqlite

# Index your own PDF (needs pip install -e ".[guidelines-build]"):
python scripts/build_guideline_index.py --pdf path/to/guideline.pdf \
    --corpus-id custom_guideline \
    --title "Custom Guideline" \
    --page-offset 0 \
    --out ~/.cache/medgemma_edge/guidelines/custom_guideline.sqlite
```

`ABSTAIN_THRESHOLD` was calibrated on this document with this embedder;
recalibrate it when either changes. To measure retrieval on the configured
document, run `python scripts/eval_guideline_rag.py --retrieval-only` (60
questions with target printed pages in
[`scripts/benchmark_questions.json`](../scripts/benchmark_questions.json)).
