# Recipes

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

Each recipe states one technical problem, shows how the reference approaches
it, and gives an example command to run, sample tool calls, and an
illustrative, unreviewed sample output to show response formatting. Run the
commands from `edge_care/` after the [Quickstart](../README.md#quickstart).

All recipes run on
[MedGemma 2 E4B 4/8-bit mixed precision (`.litertlm`)](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm):

| Recipe | Technical problem | Supporting models | Command | Needs |
|---|---|---|---|---|
| [Deterministic calculator tools](calculators.md) | Offload arithmetic from the model: prompt it to extract inputs, call a Python function, and relay its returned result | — | `ask` | Base install |
| [Rule-table tool calling](rule_table_tool_calling.md) | Prompt the model to map free text onto a rule table's boolean inputs and relay the returned fields | — | `ask` | Base install |
| [Three input paths in one session](multi_input_session.md) | Combine a rule-table tool call, an image prompt and a human-reviewed transcript in one offline process | [MedASR](https://huggingface.co/google/medasr) | `ask`, `ask --image`, `transcribe` | Base install; `[medasr]` for the transcript |
| [Local guideline retrieval](guideline_lookup.md) | Retrieve passages from a local vector index, prompt the model to cite excerpts with page numbers, and abstain when no passage matches | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0) | `ask` | Local index (`./install.sh`) |
| [Read a table from a photo](lab_report_photo.md) | Prompt a vision model to transcribe printed table rows using vision input alone | — | `ask --image` | Base install |
| [Document → JSON](document_extraction.md) | Prompt the model to extract a document image or PDF into a target JSON schema | — | `extract` | Base install; `[pdf]` for PDFs |
| [Document → FHIR R4](mdt_document_to_fhir.md) | Run the Medical Data Toolkit document-to-FHIR pipeline with the on-device model | — | `mdt` | Medical Data Toolkit (`./install.sh`) |
| [Audio transcription hand-off](medical_audio_transcription.md) | Send speech to a separate ASR model, have a person review the draft transcript, and pass on reviewed text | [MedASR](https://huggingface.co/google/medasr) | `transcribe`, `ask` | `[medasr]` extra, Hugging Face access |

## Reading a recipe

- `ask` prints the answer on stdout; `--verbose` also prints each tool call
  with its arguments and result.
- Sample outputs come from CPU runs with greedy decoding (`top_k=1`).
  They were captured before MedGemma 2 E4B became the default model, with the
  Gemma 4 E4B bundle the reference used until then, and have not been
  regenerated, so expect your output to differ. Runtime versions, prompts and
  backends change outputs too.
- Sample outputs are shown to showcase output formatting. Accuracy of
  responses has not been validated. Users are expected to independently tune
  and validate HAI-DEF models for their use cases.

## Adding a recipe

1. Create `recipes/<technique>.md`. Name the technique, not a clinical use, in
   the title.
2. State the problem, how the reference approaches it (link the code), and what
   it needs; then give one runnable example with sample tool calls,
   illustrative output, and the standard output-formatting caveat.
3. Use inputs from [`../data/`](../data/README.md), or add synthetic or openly
   licensed files with an entry in
   [`../data/ATTRIBUTION.md`](../data/ATTRIBUTION.md).
4. Add a row to the table above.
