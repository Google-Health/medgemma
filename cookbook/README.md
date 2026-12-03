# HAI-DEF Cookbook

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->
<!-- disableFinding(LINE_OVER_80) -->

[![HAI-DEF](https://img.shields.io/badge/HAI--DEF-models-4285F4.svg)](https://developers.google.com/health-ai-developer-foundations)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-HAI--DEF_Models-ffd21e.svg)](https://huggingface.co/collections/google/health-ai-developer-foundations-hai-def)
[![Developer forum](https://img.shields.io/badge/forum-join-34A853.svg)](https://discuss.ai.google.dev/c/hai-def)
[![Newsletter](https://img.shields.io/badge/newsletter-subscribe-FBBC04.svg)](https://services.google.com/fb/forms/hai-def-news/)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)

A collection of narrow Python code scaffoldings built around open-weight models
from Google's
[Health AI Developer Foundations (HAI-DEF)](https://developers.google.com/health-ai-developer-foundations),
each showcasing one possible solution to a specific technical problem.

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
> See the [full disclaimer](#disclaimer).

<p align="center">
  <img src="edge_care/docs/images/cookbook_overview.svg" alt="HAI-DEF open models (MedGemma, MedASR, and more with model cards and terms of use at goo.gle/hai-def) and HAI-DEF recipes (small Python reference code with sample data, tests, and illustrative sample output in the catalog below)." width="840">
</p>

## What's inside

### Offline recipes

[MedGemma 2 E4B 4/8-bit mixed precision](https://developers.google.com/health-ai-developer-foundations/medgemma)
([`.litertlm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm))
in an agentic configuration, runnable comfortably on mobile devices with 12 GB
of GPU memory. See [Edge care](edge_care/README.md) for the quickstart,
architecture, tests, and sample data.

| Recipe | Technical pattern illustrated | Supporting models |
|---|---|---|
| [Deterministic calculator tools](edge_care/recipes/calculators.md) | Offload arithmetic from the model: prompt it to extract typed inputs from text, call deterministic Python functions, and relay their returned results | — |
| [Rule-table tool calling](edge_care/recipes/rule_table_tool_calling.md) | Prompt the model to map free text onto a deterministic rule table's boolean arguments and relay the returned status label and text | — |
| [Three input paths in one session](edge_care/recipes/multi_input_session.md) | Combine a rule-table tool call, a direct image prompt, and human-reviewed transcript text in one offline process | [MedASR](https://huggingface.co/google/medasr) |
| [Local guideline retrieval](edge_care/recipes/guideline_lookup.md) | Retrieve passages from a local SQLite vector index by on-device cosine similarity, prompt the model to cite excerpts with printed page numbers, and abstain below a threshold | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0) |
| [Read a table from a photo](edge_care/recipes/lab_report_photo.md) | Prompt a vision model to transcribe printed table rows from a document photograph using vision input alone, with no tool calls | — |
| [Document → JSON](edge_care/recipes/document_extraction.md) | Prompt the model to extract a photographed or scanned image or PDF page into a target JSON schema locally, with no server or terminology lookup | — |
| [Document → FHIR R4](edge_care/recipes/mdt_document_to_fhir.md) | Run the open-source Medical Data Toolkit 4-stage pipeline (render, segment, extract Pydantic models, serialize HL7® FHIR® R4 Bundles) on-device | — |
| [Audio transcription hand-off](edge_care/recipes/medical_audio_transcription.md) | Produce a draft transcript of English WAV audio with a separate ASR model so a person can review and edit it before passing text to the LLM | [MedASR](https://huggingface.co/google/medasr) |

## Stay in touch

- [HAI-DEF](https://developers.google.com/health-ai-developer-foundations):
  models, model cards and terms of use
- [Hugging Face HAI-DEF collection](https://huggingface.co/collections/google/health-ai-developer-foundations-hai-def):
  open model weights
- [Developer forum](https://discuss.ai.google.dev/c/hai-def): questions,
  answers and what others are building
- [Newsletter](https://services.google.com/fb/forms/hai-def-news/): new models
  and recipes
- [Contributing](CONTRIBUTING.md): issues and pull requests for bug fixes and
  clarifications are welcome

## Disclaimer

The reference implementations and recipes in this cookbook are educational
starting points, not complete or verified solutions. This codebase shows
software techniques for narrow technical problems; the code is not
production-grade nor validated for clinical use, and does not define a clinical
workflow or intended use. To use the code, you need to set up your
runtime environment, adapt it to your programming language (it is written in
Python), harden and validate your application, and run it against your own
instance of HAI-DEF models that you have separately fine-tuned, localized, and
evaluated according to your requirements. Outputs are not intended to directly
inform clinical diagnosis, patient management decisions, treatment
recommendations, or any other direct clinical practice application. Inaccurate
outputs are possible: treat outputs as preliminary and verify them
independently. Developers are solely responsible for validation, security,
privacy, and compliance with all applicable laws and regulations.

The code in this cookbook is licensed under the [Apache License 2.0](LICENSE)
and provided "as is", without warranty. Use of MedGemma or other HAI-DEF model
weights remains governed by the
[HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
and
[Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).

## License

The code in this repository is licensed under Apache 2.0; see
[LICENSE](LICENSE). Use of MedGemma or other HAI-DEF model weights remains
governed by the
[HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
and
[Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).
Other models, data and third-party components have their own terms, listed in
the [NOTICES file](edge_care/NOTICES).
