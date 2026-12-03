# MedGemma Edge: offline reference agent

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->
<!-- disableFinding(LINE_OVER_80) -->

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LiteRT-LM](https://img.shields.io/badge/runtime-LiteRT--LM-4285F4.svg)](https://ai.google.dev/edge/litert-lm/overview)
[![Runs offline](https://img.shields.io/badge/runs-offline-34A853.svg)](#quickstart)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)

A narrow, illustrative offline reference agent that runs
[MedGemma 2](https://developers.google.com/health-ai-developer-foundations/medgemma)
and [EmbeddingGemma 2](https://ai.google.dev/gemma/docs/embeddinggemma) on your
own machine with [LiteRT-LM](https://ai.google.dev/edge/litert-lm/overview)
([GitHub](https://github.com/google-ai-edge/LiteRT-LM)) — no server and no
network after setup — showing how to wire an on-device model to Python tools, a
local [SQLite](https://www.sqlite.org/) guideline index, document extraction and
[MedASR](https://developers.google.com/health-ai-developer-foundations/medasr)
speech transcription.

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
  <img src="docs/images/edge_care_overview.svg" alt="edge_care building blocks in one offline Python process: tool calling, guideline retrieval, document understanding and speech hand-off" width="840">
</p>

## What's inside

All recipes below run on
[MedGemma 2 E4B 4/8-bit mixed precision (`.litertlm`)](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm):

| Building block | Recipes | Supporting models |
|---|---|---|
| **Tool calling:** prompts the model to delegate arithmetic and rule lookups to Python functions | [Calculators](recipes/calculators.md) · [Rule tables](recipes/rule_table_tool_calling.md) | — |
| **Guideline retrieval:** retrieves local passages with page numbers, or abstains below a threshold | [Guideline retrieval](recipes/guideline_lookup.md) | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0) |
| **Document understanding:** maps photos and PDFs into JSON or HL7® FHIR® R4 Bundle shapes | [Read a table](recipes/lab_report_photo.md) · [Document → JSON](recipes/document_extraction.md) · [Document → FHIR R4](recipes/mdt_document_to_fhir.md) | — |
| **Speech hand-off:** MedASR produces a draft transcript for human review before text is sent to the LLM | [Audio hand-off](recipes/medical_audio_transcription.md) · [Three inputs, one session](recipes/multi_input_session.md) | [MedASR](https://huggingface.co/google/medasr) |

## Quickstart

Run from `edge_care/` with Python 3.10 or newer (3.11 or newer for `mdt`). The
LLM and MedASR are gated on Hugging Face: first accept the
[HAI-DEF terms of use](https://developers.google.com/health-ai-developer-foundations/terms)
on each model page (links in [Models](#models)).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .        # medgemma_edge and huggingface_hub (provides the `hf` command)
hf auth login           # once, or set HF_TOKEN
./install.sh            # Medical Data Toolkit, model bundles, local guideline index
python -m medgemma_edge ask "Calculate BMI for 70 kg and 1.75 m and eGFR for a 65-year-old male, creatinine 1.8 mg/dL" --verbose
python -m medgemma_edge chat   # multi-turn; Ctrl-D to quit
```

After setup, the package runs locally without network calls; answers take tens of seconds on a
laptop-class CPU. `--verbose` prints each tool call with its arguments and
result. `./install.sh` checks Hugging Face access before the large installs and
downloads; `./install.sh --help` lists each step and how to skip it. For
runnable example commands covering the other building blocks (`--image`,
guideline retrieval, rule tables, `extract`, `mdt`, and `transcribe`), see
[`recipes/`](recipes/README.md); for the full CLI subcommand and flag summary,
see [`src/medgemma_edge/README.md`](src/medgemma_edge/README.md#command-line).

## Find your way around

| Folder | What you find there |
|---|---|
| [`recipes/`](recipes/README.md) | One page per technique, with an example command and illustrative sample output |
| [`src/medgemma_edge/`](src/medgemma_edge/README.md) | The Python package and its command line |
| [`src/medgemma_edge/tools/`](src/medgemma_edge/tools/README.md) | The four functions the model can call, and how to add yours |
| [`data/`](data/README.md) | Synthetic or openly licensed sample inputs |
| [`scripts/`](scripts/README.md) | Build a local guideline index and evaluate retrieval |
| [`tests/`](tests/README.md) | Unit tests (no model) and integration tests (real models) |
| [`docs/`](docs/README.md) | Architecture and design notes |

Also at the top level: [`install.sh`](install.sh), [`.env.example`](.env.example)
(configuration settings) and [`NOTICES`](NOTICES) (third-party terms).

## Models

| Role | Hugging Face repo | Size | Terms |
|---|---|---|---|
| LLM | [`litert-community/medgemma-2-e4b-it-litert-lm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm) | 4.69 GB | HAI-DEF terms of use (gated) |
| Embedder | [`litert-community/embeddinggemma-2-text-270m-litert-lm`](https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm) | 165 MB | Apache 2.0 |
| Speech recognition | [`google/medasr`](https://huggingface.co/google/medasr) | 105M parameters | HAI-DEF terms of use (gated); English only |

The weights download to your Hugging Face cache on first use.
[`config.py`](src/medgemma_edge/config.py) is the only file that names a
model: set `EDGE_MODEL_REPO` and `EDGE_MODEL_FILE` to run another `.litertlm`
bundle, or `EDGE_MODEL_PATH` to use a file you already have.

## More details

<details>
<summary>Install extras, settings, latency and guardrails</summary>

**Install extras**

| Install | Adds | Needed for |
|---|---|---|
| `pip install -e .` | `litert-lm-api`, `huggingface_hub` | `download`, `ask`, `chat`, `extract` on PNG/JPEG |
| `.[pdf]` | `pypdfium2`, `Pillow` | `extract` on PDFs |
| `.[guidelines-build]` | `docling`, `chonkie[semantic]`, `numpy`, `pypdf` | Building the local guideline index (`./install.sh` installs it) |
| `.[medasr]` | `torch`, `transformers>=5.0` | `transcribe` (for CPU-only torch, first run `pip install torch --index-url https://download.pytorch.org/whl/cpu`) |
| `.[dev]` | `pytest`, `ruff`, `mypy` | Tests and linting |
| `./install.sh` | Medical Data Toolkit v2.0.0 (sparse clone), its `requirements-core.txt`, `google-fhir-core` and `google-fhir-r4` 0.11.0 | `mdt`. Given your licensed LOINC or SNOMED CT files, it also builds the coding knowledge bases (`requirements-kb.txt`); some of those builders call a hosted LLM API with your `API_KEY` |

**Settings** are environment variables or a `.env` file in `edge_care/`;
[`.env.example`](.env.example) lists all of them with their defaults. The ones
you are most likely to change:

| Variable | Use |
|---|---|
| `EDGE_MODEL_PATH`, `EDGE_EMBED_MODEL_PATH`, `EDGE_ASR_MODEL_PATH` | Use local model files instead of downloading |
| `EDGE_BACKEND` | `cpu` (default) or `gpu` (OpenCL or Metal; fails at load without a GPU driver) |
| `EDGE_THINKING_BUDGET` | Reasoning tokens before the answer; defaults to `512` for `chat`/`ask` and `0` for `extract`/`mdt` (`0` turns thinking off for all commands) |
| `EDGE_GUIDELINE_DIR` | Where the local guideline index lives (default `~/.cache/medgemma_edge/guidelines`) |
| `EDGE_MDT_PATH`, `EDGE_MDT_CODING_CONFIG` | Medical Data Toolkit checkout; LOINC/SNOMED CT knowledge-base config for `mdt` |

**Hardware and latency**, measured on a 12-core x86_64 Linux CPU with thinking
off, using the Gemma 4 E4B bundle that the reference ran before MedGemma 2 E4B
became the default (not re-measured since):

| Step | Time |
|---|---|
| LLM load (first run / warm file cache) | about 14 s / under 1 s |
| Text prompt with one or two tool calls | 20-60 s |
| Image prompt (512×512 JPEG) | 25-75 s |
| Document image → JSON (1241×1754 PNG) | 60-95 s |
| `mdt` on a single-page document | 80-150 s |

Peak memory is about 5 GB (the model files are memory-mapped). Images must be
JPEG or PNG; audio for `transcribe` must be 16 kHz mono 16-bit PCM WAV.

**Guardrails in the code**

- The system prompt instructs the model to call a tool for calculations and
  rule-table labels, and instructs it not to answer guideline questions from
  memory or recommend doses.
- `search_guidelines` returns no passages below its relevance threshold, and
  the system prompt instructs the model to state that no matching passage was
  found.
- Human-in-the-loop transcription: in this reference, `transcribe` returns a
  draft transcript for a person to review (or an error and no transcript) so
  the intended workflow passes only human-reviewed text to the LLM.
- Tool results and `mdt` CLI payloads include a research-use disclaimer field,
  and the system prompt asks the model to end replies with one.

These are prompt and code conventions of a research reference, not safety
controls of a product. Responses in the recipes are shown to showcase output
formatting; accuracy has not been validated, and users are expected to
independently tune and validate HAI-DEF models for their use cases.

</details>

## Stay in touch

- [HAI-DEF](https://developers.google.com/health-ai-developer-foundations):
  models, model cards and terms of use
- [Developer forum](https://discuss.ai.google.dev/c/hai-def): questions,
  answers and what others are building
- [Newsletter](https://services.google.com/fb/forms/hai-def-news/): new models
  and recipes

## Disclaimer

This reference implementation and its recipes are educational starting points,
not complete or verified solutions. This codebase shows software techniques for
narrow technical problems; the code is not production-grade nor validated for
clinical use, and does not define a clinical workflow or intended use. To use
the code, you need to set up your runtime environment, adapt it to your
programming language (it is written in Python), harden and validate your
application, and run it against your own instance of HAI-DEF models that you
have separately fine-tuned, localized, and evaluated according to your
requirements. Outputs are not intended to directly inform clinical diagnosis,
patient management decisions, treatment recommendations, or any other direct
clinical practice application. Inaccurate outputs are possible: treat
outputs as preliminary and verify them independently. Developers are solely
responsible for validation, security, privacy, and compliance with all
applicable laws and regulations.

The code in this folder is licensed under the [Apache License 2.0](LICENSE) and
provided "as is", without warranty. Use of MedGemma or other HAI-DEF model
weights remains governed by the
[HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
and
[Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).

## License

The code in this folder is licensed under Apache 2.0 ([`LICENSE`](LICENSE)).
Use of MedGemma or other HAI-DEF model weights remains governed by the
[HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
and
[Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).
Third-party software, other models, data and documents have their own terms:
see [`NOTICES`](NOTICES) and [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).
