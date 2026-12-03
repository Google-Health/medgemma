# Tests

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

`pytest` suites for the [`medgemma_edge`](../src/medgemma_edge/README.md)
package. Unit tests need no model and no network; integration tests load the
real models and are skipped unless `EDGE_RUN_MODEL=1`.

**Passing tests show that the code does what it was written to do; they are not clinical validation.**

```bash
# From edge_care/, in your virtual environment:
pip install -e ".[dev,guidelines-build]"
pytest                                                        # unit tests: seconds, no model, no network
EDGE_RUN_MODEL=1 pytest tests/integration_test_model.py       # real LLM on CPU, about 2 min
EDGE_RUN_MODEL=1 pytest tests/integration_test_mdt.py         # real LLM + Medical Data Toolkit, about 8 min
EDGE_RUN_MODEL=1 pytest tests/integration_test_transcribe.py  # real MedASR ([medasr] extra + Hugging Face access)
ruff check src tests scripts && ruff format --check src tests scripts
```

## Unit tests

| File | What it checks |
|---|---|
| [`test_agent.py`](test_agent.py) | The four tools are registered with typed schemas; the system prompt references the registered tools and the disclaimer; `Chat.send` returns text and recorded tool calls and takes no audio |
| [`test_calculators.py`](test_calculators.py) | BMI and eGFR reference test cases, including ages under 18 |
| [`test_wellbeing.py`](test_wellbeing.py) | `check_general_wellbeing`: inputs → status, including ages under 18 |
| [`test_guidelines.py`](test_guidelines.py) | Manifest download and SHA-256 check, index build, table repair, ranking, corpus filter, abstention floor, embedder parity |
| [`test_documents.py`](test_documents.py) | `DOCUMENT_SCHEMA` prompt, JSON parsing, PDF rendering |
| [`test_mdt.py`](test_mdt.py) | Medical Data Toolkit adapter: loading, LiteRT-LM client, compact schemas, multi-segment routing, FHIR Bundle output |
| [`test_transcribe.py`](test_transcribe.py) | WAV checks, error codes, no transcript on failure, CLI (a fake ASR pipeline stands in for `transformers`) |
| [`test_config.py`](test_config.py) | Settings defaults and environment overrides |
| [`test_install_sh.py`](test_install_sh.py) | `install.sh` option parsing, Medical Data Toolkit checkout and dependency checks, knowledge-base builder wiring |

## Integration tests

| File | Needs | What it checks |
|---|---|---|
| [`integration_test_model.py`](integration_test_model.py) | The LLM and embedder bundles (one smoke test also needs the downloaded index) | Sample prompts exercise tool calling (eGFR, rule table, guideline search) and check for the disclaimer; `extract` returns JSON for a sample card |
| [`integration_test_mdt.py`](integration_test_mdt.py) | The LLM bundle, the Medical Data Toolkit (`EDGE_MDT_PATH`) | `mdt` produces records and FHIR Bundles for the sample documents |
| [`integration_test_transcribe.py`](integration_test_transcribe.py) | `[medasr]` extra, Hugging Face access to `google/medasr` | MedASR transcribes the sample recording |
