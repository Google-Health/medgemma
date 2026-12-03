# `medgemma_edge` package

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
> See the [full disclaimer](../../README.md#disclaimer).

The Python package behind `python -m medgemma_edge`. There is no server:
LiteRT-LM loads the model files into this process and runs the tool-calling
loop itself. The code is small enough to read in one sitting.

## Modules, in reading order

| Module | What it does |
|---|---|
| [`config.py`](config.py) | `Settings.from_env()` reads `EDGE_*` settings (environment or `.env`). The only file that names the models (`MODEL_REPO`, `DEFAULT_MODEL_FILE`, `EMBED_MODEL_*`, `ASR_MODEL_REPO`). |
| [`model.py`](model.py) | The only module that imports LiteRT-LM: downloads each bundle once, loads the engine (with the vision encoder) and the embedder, opens conversations. |
| [`agent.py`](agent.py) | `SYSTEM_PROMPT`, the tool list, and `Chat.send(prompt, image=)` → `Turn(text, tool_calls)`. `_ToolRecorder` records tool calls and results. |
| [`tools/`](tools/README.md) | The four functions the model can call, and how to add one. |
| [`documents.py`](documents.py) | Document image or PDF page → target JSON schema (`extract`). |
| [`mdt.py`](mdt.py) | Adapter that runs the Medical Data Toolkit document-to-FHIR pipeline with the LiteRT-LM engine (`mdt`). |
| [`transcribe.py`](transcribe.py) | 16 kHz mono WAV → MedASR draft transcript, or an `error_code` and no transcript (`transcribe`). |
| [`guideline_index.py`](guideline_index.py) | Downloads, SHA-256-checks, chunks and embeds a PDF into a local SQLite index (used at setup, not at query time). |
| [`__main__.py`](__main__.py) | The command line. |

## Command line

| Command | What it does |
|---|---|
| `download [--medasr] [--skip-guidelines]` | Downloads the model bundles (and MedASR with `--medasr`), then builds the local guideline index |
| `ask "<prompt>" [--image F] [--verbose]` | Answers one prompt; `--verbose` also prints each tool call |
| `chat [--verbose]` | Multi-turn chat; Ctrl-D or `exit` to quit |
| `extract --document F [--page N]` | Document image or PDF page → JSON |
| `mdt <file> [--out DIR] [--json]` | Document → Medical Data Toolkit records and FHIR R4 Bundles |
| `transcribe F.wav [--json]` | English audio → MedASR transcript |

Answers go to stdout; the model banner, timings and notes go to stderr.

## One turn

```
prompt (+ image) ──► Chat.send ──► litert_lm.Conversation (system prompt + 4 tool schemas)
                                        │  the model emits a tool call
                                        ▼
                                   Python function runs in-process ──► dict result back to the model
                                        │
                                        ▼
                                   model reply text, streamed ──► Turn(text, tool_calls)
```

- LiteRT-LM builds each tool schema from the function signature and docstring,
  parses the model's call, runs the function and returns the result to the
  model. The package only declares the tools, writes the system prompt and
  records what happened.
- The system prompt instructs the model to call a tool for calculations and
  rule-table labels, instructs it not to answer guideline questions from memory
  or recommend doses, and asks the model to end replies with
  `ANSWER_DISCLAIMER`. The code does not enforce that last rule;
  [`tests/integration_test_model.py`](../../tests/integration_test_model.py)
  checks for it on sample prompts.
- Sampling uses greedy decoding (`top_k=1`, temperature 0) to reduce variation
  across runs. Thinking defaults to a 512-token budget for `chat`/`ask` and is
  off (`0`) for `extract`/`mdt`; `EDGE_THINKING_BUDGET` overrides all commands.
- Tool result dictionaries include `"disclaimer": TOOL_DISCLAIMER`
  ([`tools/common.py`](tools/common.py)).

Diagrams and design notes: [`docs/architecture.md`](../../docs/architecture.md).

## Use it from Python

```python
from medgemma_edge.agent import Chat
from medgemma_edge.config import Settings
from medgemma_edge.model import make_engine

settings = Settings.from_env()
engine = make_engine(settings)  # once per process; downloads the bundle on first use
chat = Chat(engine, settings)   # once per conversation
turn = chat.send("BMI for 70 kg, 175 cm?")
print(turn.text)
for call in turn.tool_calls:    # ToolCall(name, args, result)
    print(call.name, call.args, call.result)
chat.close()
```
