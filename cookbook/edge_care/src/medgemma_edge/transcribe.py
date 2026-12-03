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

"""Speech to text with MedASR, before passing text to the language model.

    result = transcribe("dictation.wav", settings)
    result["status"]      -> "success" or "error"
    result["transcript"]  -> MedASR's draft text (success only)

In the reference workflow, MedASR (``google/medasr``, a 105M-parameter Conformer-CTC model
for English medical speech) turns the recording into a draft transcript, a person reads and
edits that text, and the reviewed text is passed to the language model (``Chat.send``); audio
is not sent directly to ``Chat.send``.

MedASR runs through the Hugging Face ``transformers`` speech recognition pipeline. That needs
the optional ``[medasr]`` extra (``torch`` and ``transformers``); they are imported lazily, so
the base install and the unit tests work without them. Input is a 16 kHz mono 16-bit PCM WAV
(MedASR's input format), read with the standard-library ``wave`` module, so no ``ffmpeg`` is
needed. Long recordings are chunked as in the MedASR model card (20 s windows, 2 s stride).

There is no fallback. If MedASR cannot run (extra missing, model not downloadable, wrong file
format, empty output, ...), ``transcribe`` returns ``"status": "error"`` with an
``error_code`` and no transcript; it does not synthesize a fallback transcript.

MedASR is trained on English only (model card, "Limitations"). It is governed by the Health AI
Developer Foundations terms of use: https://developers.google.com/health-ai-developer-foundations/terms
There is no official LiteRT export of MedASR; a phone build needs its own conversion.

WARNING: research and development only. Not a medical device; transcripts must be checked by
the health worker and outputs by a qualified health professional.
"""

from __future__ import annotations

import array
import functools
import importlib.util
import logging
import sys
import wave
from pathlib import Path
from typing import Any

from medgemma_edge.config import Settings
from medgemma_edge.tools.common import TOOL_DISCLAIMER

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # MedASR input: mono 16 kHz (model card).
# Chunking parameters from the MedASR model card pipeline example.
CHUNK_LENGTH_S = 20
STRIDE_LENGTH_S = 2
SUPPORTED_LANGUAGES = ("en",)
INSTALL_HINT = 'Install the MedASR extra: pip install -e ".[medasr]" (torch + transformers>=5.0).'
GATED_HINT = (
    "google/medasr is gated: accept the Health AI Developer Foundations terms on "
    "https://huggingface.co/google/medasr, authenticate with `hf auth login` (or HF_TOKEN), "
    "then run `python -m medgemma_edge download --medasr`, or set EDGE_ASR_MODEL_PATH to a "
    "local copy. With HF_HUB_OFFLINE=1 the model must already be in the cache."
)

TRANSCRIPT_NOTE = (
    "Machine transcription by MedASR; it may contain recognition errors. The health worker "
    "must read it and confirm or correct it before it is used. The pipeline gives no "
    "confidence score."
)
NO_TRANSCRIPT_NOTE = (
    "No transcript was produced. Do not describe, guess or summarise the recording, and do "
    "not record any findings from it."
)


class _WavError(Exception):
    """The input file is not a WAV file MedASR can take (16 kHz mono 16-bit PCM)."""

    def __init__(self, code: str, message: str) -> None:
        """Initializes the error with a machine-readable code and a human-readable message.

        Args:
            code: Machine-readable ``error_code`` for the result dict.
            message: Human-readable description of the problem.
        """
        super().__init__(message)
        self.code = code


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Build a structured error result without a transcript field.

    Args:
        code: Machine-readable error code.
        message: Human-readable description of the failure.
        **extra: Additional fields to include (e.g. ``hint``, ``audio_path``).

    Returns:
        The error result dictionary.
    """
    return {
        "status": "error",
        "error_code": code,
        "error": message,
        **extra,
        "note": NO_TRANSCRIPT_NOTE,
        "disclaimer": TOOL_DISCLAIMER,
    }


def medasr_available() -> bool:
    """Whether the ``[medasr]`` extra (torch, transformers and their numpy) is installed."""
    return all(
        importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "numpy")
    )


def asr_model_source(settings: Settings) -> str:
    """Return what the pipeline loads: the local MedASR copy if set, else the repo ID.

    Args:
        settings: Runtime configuration (``asr_model_path`` / ``asr_model_repo``).

    Returns:
        A local directory path or a Hugging Face repository ID.
    """
    return settings.asr_model_path or settings.asr_model_repo


def ensure_asr_model(settings: Settings) -> str:
    """Return a local MedASR directory, downloading the repo to the HF cache if needed.

    Args:
        settings: Runtime configuration (``asr_model_path`` / ``asr_model_repo``).

    Returns:
        Filesystem path of the MedASR model directory.
    """
    if settings.asr_model_path:
        return settings.asr_model_path
    from huggingface_hub import snapshot_download

    return str(snapshot_download(repo_id=settings.asr_model_repo))


def read_wav(path: Path) -> array.array[int]:
    """Read a 16 kHz mono 16-bit PCM WAV file into signed 16-bit samples (stdlib only).

    Args:
        path: Path to the WAV file.

    Returns:
        The samples as an ``array.array("h")``.

    Raises:
        _WavError: The file is not a readable WAV, or not 16 kHz mono 16-bit PCM.
    """
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as e:
        raise _WavError(
            "unsupported_format", f"Not a readable PCM WAV file ({type(e).__name__}: {e})."
        ) from e
    if (rate, channels, width) != (SAMPLE_RATE, 1, 2):
        raise _WavError(
            "unsupported_wav_format",
            f"MedASR needs 16 kHz mono 16-bit PCM WAV; got {rate} Hz, {channels} channel(s), "
            f"{8 * width}-bit.",
        )
    samples = array.array("h")
    samples.frombytes(frames[: len(frames) - len(frames) % 2])
    if sys.byteorder == "big":  # WAV data is little-endian.
        samples.byteswap()
    return samples


def _as_float_array(samples: array.array[int]) -> Any:
    """Convert 16-bit samples to the float32 numpy array in [-1, 1] the pipeline expects.

    Args:
        samples: Signed 16-bit PCM samples.

    Returns:
        A ``numpy.ndarray`` of dtype float32.
    """
    import numpy as np

    return np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0


@functools.lru_cache(maxsize=1)
def _get_pipeline(model: str, use_gpu: bool) -> Any:
    """Load the MedASR pipeline once per process (load failures are not cached).

    Args:
        model: Hugging Face repo ID or local directory of the model.
        use_gpu: Run on CUDA when one is available (``EDGE_BACKEND=gpu``).

    Returns:
        A ``transformers`` automatic-speech-recognition pipeline.
    """
    import torch
    from transformers import pipeline

    device = 0 if use_gpu and torch.cuda.is_available() else -1
    logger.info("Loading %s on %s.", model, "GPU" if device == 0 else "CPU")
    return pipeline(task="automatic-speech-recognition", model=model, device=device)


def _strip_special_tokens(text: str, pipe: Any) -> str:
    """Remove tokenizer special tokens (e.g. ``</s>``) that CTC decoding leaves in the text.

    Args:
        text: Raw pipeline output text.
        pipe: The pipeline, whose tokenizer lists its special tokens.

    Returns:
        The text without special tokens and with whitespace collapsed.
    """
    for token in getattr(getattr(pipe, "tokenizer", None), "all_special_tokens", None) or []:
        if token:
            text = text.replace(token, " ")
    return " ".join(text.split())


def transcribe(audio_path: str | Path, settings: Settings, language: str = "en") -> dict[str, Any]:
    """Transcribe an English dictation (16 kHz mono 16-bit PCM WAV) with MedASR.

    Args:
        audio_path: Path to the WAV file.
        settings: Runtime configuration (MedASR repo or local path, backend).
        language: Language of the recording; MedASR supports English (``"en"``) only.

    Returns:
        On success: ``status="success"``, ``transcript``, ``model``, ``language``,
        ``audio_duration_seconds``, ``audio_path``, ``note``, ``disclaimer``. On failure:
        ``status="error"``, ``error_code``, ``error``, ``hint`` (when actionable), ``note``,
        ``disclaimer``, and no transcript.
    """
    path = Path(audio_path)
    model = asr_model_source(settings)
    lang = (language or "en").strip().lower().replace("_", "-")
    if lang.split("-")[0] not in SUPPORTED_LANGUAGES:
        return _error(
            "unsupported_language",
            f"MedASR supports English only; got language={language!r}.",
            hint="MedASR is trained on English audio only (model card).",
            audio_path=str(path),
        )
    if not path.is_file():
        return _error(
            "file_not_found", f"Audio file not found: {str(path)!r}", audio_path=str(path)
        )
    if path.suffix.lower() != ".wav":
        return _error(
            "unsupported_format",
            f"Unsupported audio format {path.suffix!r}; MedASR here takes a .wav file.",
            hint="Convert first, e.g. `ffmpeg -i in.m4a -ac 1 -ar 16000 -c:a pcm_s16le out.wav`.",
            audio_path=str(path),
        )
    try:
        samples = read_wav(path)
    except _WavError as e:
        return _error(
            e.code,
            str(e),
            hint="Convert with `ffmpeg -i in.wav -ac 1 -ar 16000 -c:a pcm_s16le out.wav`.",
            audio_path=str(path),
        )
    if not samples:
        return _error("audio_empty", "The WAV file contains no audio.", audio_path=str(path))
    duration = round(len(samples) / SAMPLE_RATE, 1)

    if not medasr_available():
        return _error(
            "medasr_not_installed",
            "MedASR cannot run: torch and/or transformers are not installed.",
            hint=INSTALL_HINT,
            audio_path=str(path),
        )
    try:
        pipe = _get_pipeline(model, settings.backend == "gpu")
    except Exception as e:  # noqa: BLE001 - any load failure means no transcript.
        logger.info("Could not load %s: %s", model, e)
        return _error(
            "medasr_load_failed",
            f"Could not load MedASR {model!r}: {type(e).__name__}: {e}",
            hint=GATED_HINT,
            model=model,
            audio_path=str(path),
        )
    try:
        result = pipe(
            {"raw": _as_float_array(samples), "sampling_rate": SAMPLE_RATE},
            chunk_length_s=CHUNK_LENGTH_S,
            stride_length_s=STRIDE_LENGTH_S,
        )
    except Exception as e:  # noqa: BLE001 - any inference failure means no transcript.
        logger.info("MedASR failed on %s: %s", path, e)
        return _error(
            "transcription_failed",
            f"MedASR inference failed: {type(e).__name__}: {e}",
            model=model,
            audio_path=str(path),
        )

    text = result.get("text") if isinstance(result, dict) else None
    transcript = _strip_special_tokens(text, pipe) if isinstance(text, str) else ""
    if not any(ch.isalnum() for ch in transcript):
        return _error(
            "empty_transcript",
            "MedASR returned no speech for this recording (silence, noise or unintelligible).",
            model=model,
            audio_duration_seconds=duration,
            audio_path=str(path),
        )
    return {
        "status": "success",
        "transcript": transcript,
        "model": model,
        "language": "en",
        "audio_duration_seconds": duration,
        "audio_path": str(path),
        "note": TRANSCRIPT_NOTE,
        "disclaimer": TOOL_DISCLAIMER,
    }
