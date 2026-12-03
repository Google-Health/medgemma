# Recipe: Audio transcription hand-off (MedASR → reviewed text → on-device LLM)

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

**Problem.** Insert a human in the loop when speech transcription needs to be
reviewed before reaching the LLM: a separate speech recognition model produces
a draft transcript, a person reviews and edits it, and the reviewed text is
passed to the LLM. When recognition fails, the script returns an error rather
than synthesizing a fallback transcript.

**How the reference does it.**
[`transcribe.py`](../src/medgemma_edge/transcribe.py) runs
[MedASR](https://huggingface.co/google/medasr) (`google/medasr`) through the
Hugging Face `transformers` speech recognition pipeline. `Chat.send` in
[`agent.py`](../src/medgemma_edge/agent.py) takes text only (a test checks
this), so the review step sits between the two commands:

```
audio (WAV) ──► MedASR ──► transcript ──► person reviews and corrects ──► reviewed text ──► LLM + tools ──► answer
               transcribe                                                                   ask / chat
```

| Step | Command | Model |
|---|---|---|
| 1. Transcribe | `python -m medgemma_edge transcribe data/sample_audio_interview.wav` | MedASR on `transformers` |
| 2. Review | a person reads the transcript and fixes misheard words | — |
| 3. Use the text | `python -m medgemma_edge ask "Confirmed dictation: ..."` | MedGemma 2 E4B on LiteRT-LM, with its four tools |

If MedASR cannot run, `transcribe` returns `"status": "error"` with an
`error_code` and **no transcript**, writes no transcript to stdout, and exits 1.

Sample: `data/sample_audio_interview.wav`, a 16 s English recording of a
scripted patient consultation (HumynLabs, CC BY 4.0; the spoken text is in
[`data/ATTRIBUTION.md`](../data/ATTRIBUTION.md)).

## Why a separate ASR model instead of native audio

MedGemma 2 supports native audio input, and some use cases benefit from passing
audio directly to the model. Putting MedASR in front of MedGemma instead is
useful when:

- **Human review of the transcript is desired before downstream use.**
  Separating ASR from the LLM inserts a human in the loop to review and edit the
  draft transcript before passing text to the model.
- **Speech-to-text requires heavy fine-tuning.** Adapting to a new accent or
  adding a new language is often more cost-effective by fine-tuning a dedicated
  ASR model like MedASR (see the
  [MedASR fine-tuning tutorial](https://github.com/google-health/medasr/blob/main/notebooks/fine_tune_with_hugging_face.ipynb))
  in front of MedGemma rather than fine-tuning native audio on the full
  multimodal LLM. For non-English languages, the holistic solution often also
  benefits from translating the localized transcript into English before
  passing it to MedGemma:

<p align="center">
  <img src="../docs/images/multilingual_asr_pipeline.svg" alt="Multilingual speech pipeline: Audio signal (data) to Internationalized MedASR* (model) to Text (data) to English Translator Model outside of this cookbook (model) to MedGemma (model). * Internationalization is outside of this cookbook; see the MedASR fine-tuning tutorial." width="840">
</p>

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch, if you prefer it
pip install -e ".[medasr]"                                           # torch + transformers>=5.0
hf auth login                                                        # MedASR is gated
python -m medgemma_edge download --medasr                            # LLM + embedder + MedASR
```

- **Terms.** `google/medasr` is gated on Hugging Face: accept the
  [Health AI Developer Foundations terms of use](https://developers.google.com/health-ai-developer-foundations/terms)
  on [its model page](https://huggingface.co/google/medasr), then
  authenticate with `hf auth login` (or `HF_TOKEN`). The weights download to
  your Hugging Face cache. Set `EDGE_ASR_MODEL_PATH` to use a local copy, or
  `EDGE_ASR_MODEL_REPO` to use a fine-tuned derivative.
- **English only.** MedASR is trained on English speech (model card,
  "Limitations").
- **Input.** 16 kHz mono 16-bit PCM WAV, read with the standard-library `wave`
  module (no `ffmpeg` at run time). Convert other recordings first, for example
  `ffmpeg -i in.m4a -ac 1 -ar 16000 -c:a pcm_s16le out.wav`. Long recordings
  are chunked as in the model card (20 s windows, 2 s stride).
- **On a phone.** Here MedASR runs with PyTorch and `transformers` on a
  laptop-class CPU. There is no official LiteRT export of MedASR, so a phone
  build needs its own conversion of the model.

## Example

### Step 1: transcribe

```bash
python -m medgemma_edge transcribe data/sample_audio_interview.wav
```

The transcript goes to stdout; the model name, timing, the "machine
transcription may contain errors" note and the disclaimer go to stderr.
`--json` prints the full result.

```text
doctor my third visit and I am hopeful but not fully better. Joint pain is slightly it mornings at tough and I am exhausted. The last prescription helped a bit. Can you adjust it? I want to feel like myself again.

Machine transcription by MedASR; it may contain recognition errors. The health worker must read it and confirm or correct it before it is used. The pipeline gives no confidence score.
Research use only; not validated for clinical decisions.
```

### Step 2: review and edit

This sample draft transcript differs from the spoken text: *"Joint pain is
slightly it mornings at tough"* is a recognition error for *"Joint pain eased
slightly, yet mornings are tough"*. This illustrates why a person reads and
edits the draft transcript before passing it downstream. An illustrative
reviewed text:

```text
Doctor, my third visit, and I'm hopeful but not fully better. Joint pain eased slightly, yet mornings are tough, and I'm exhausted. The last prescription helped a bit. Can you adjust it? I want to feel like myself again.
```

If words cannot be recovered, re-record or type them; the script does not fill
in missing words.

### Step 3: send the reviewed text to the on-device model

```bash
python -m medgemma_edge ask "Confirmed dictation from a patient visit: \"Doctor, my third visit, and I'm hopeful but not fully better. Joint pain eased slightly, yet mornings are tough, and I'm exhausted. The last prescription helped a bit. Can you adjust it? I want to feel like myself again.\" List the symptoms the patient reports and what she asks for." --verbose
```

Illustrative sample output (unreviewed; captured with Gemma 4 E4B bundle, CPU, 36 s; no tool call):

```markdown
The patient reports the following symptoms:
*   Joint pain (eased slightly)
*   Tough mornings
*   Exhaustion

The patient asks for:
*   An adjustment to her current prescription.

**DISCLAIMER: This output is generated by an AI research tool and has NOT been validated for clinical use. A qualified health professional must review it before any clinical decision.**
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

No tool is called because the text holds no values a tool takes. Reviewed text
is an ordinary prompt: when it does hold such values (for example *"weight
70 kg, height 1.75 m"*), the model is prompted to call the tool as for typed
input (see [`calculators.md`](calculators.md)). Rule 3 of the system prompt
instructs the model not to recommend doses.

## When transcription is not possible

Sample error output (captured with this package where `google/medasr` was not
accessible due to no Hugging Face login):

```bash
python -m medgemma_edge transcribe data/sample_audio_interview.wav --json
```

```json
{
  "status": "error",
  "error_code": "medasr_load_failed",
  "error": "Could not load MedASR 'google/medasr': OSError: You are trying to access a gated repo. ...",
  "hint": "google/medasr is gated: accept the Health AI Developer Foundations terms on https://huggingface.co/google/medasr, authenticate with `hf auth login` (or HF_TOKEN), then run `python -m medgemma_edge download --medasr`, or set EDGE_ASR_MODEL_PATH to a local copy. With HF_HUB_OFFLINE=1 the model must already be in the cache.",
  "model": "google/medasr",
  "audio_path": "data/sample_audio_interview.wav",
  "note": "No transcript was produced. Do not describe, guess or summarise the recording, and do not record any findings from it.",
  "disclaimer": "Research use only; not validated for clinical decisions."
}
```

| `error_code` | Cause |
|---|---|
| `unsupported_language` | language other than English |
| `file_not_found` / `unsupported_format` | bad path, not a `.wav`, or not a readable PCM WAV |
| `unsupported_wav_format` | not 16 kHz mono 16-bit PCM (for example 44.1 kHz or stereo); convert with `ffmpeg` |
| `audio_empty` | the WAV has no samples |
| `medasr_not_installed` | `torch` or `transformers` missing: `pip install -e ".[medasr]"` |
| `medasr_load_failed` | model not downloadable (terms not accepted, no login, offline without a cached copy, wrong `EDGE_ASR_MODEL_*`) |
| `transcription_failed` | inference error (for example out of memory) |
| `empty_transcript` | no speech recognized (silence or noise) |

When no transcript is produced, no text is queued for review or sent to the
model.

## Tests

```bash
pytest tests/test_transcribe.py                               # fake pipeline, no torch, no model
EDGE_RUN_MODEL=1 pytest tests/integration_test_transcribe.py  # real MedASR; skips if torch/transformers or model access is missing
```
