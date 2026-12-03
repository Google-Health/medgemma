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

"""MedASR on the real model. Skipped unless EDGE_RUN_MODEL=1 and the [medasr] extra is installed.

pip install -e ".[medasr]" && hf auth login   # google/medasr is gated (HAI-DEF terms)
EDGE_RUN_MODEL=1 pytest tests/integration_test_transcribe.py
"""

import array
import os
import re
import wave
from pathlib import Path

import pytest

from medgemma_edge import transcribe as transcribe_module
from medgemma_edge.config import Settings
from medgemma_edge.transcribe import transcribe

pytestmark = pytest.mark.skipif(
    os.environ.get("EDGE_RUN_MODEL") != "1", reason="set EDGE_RUN_MODEL=1 to run the model"
)
SETTINGS = Settings.from_env()
SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_audio_interview.wav"
# Spoken text of the sample (data/ATTRIBUTION.md; HumynLabs, CC BY 4.0).
REFERENCE = (
    "Doctor, my third visit, and I'm hopeful but not fully better. Joint pain eased "
    "slightly, yet mornings are tough, and I'm exhausted. The last prescription helped a "
    "bit. Can you adjust it? I want to feel like myself again."
)


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("i'm", "i am")).split()


def _wer(ref: str, hyp: str) -> float:
    """Word error rate: Levenshtein distance over words / reference length."""
    r, h = _words(ref), _words(hyp)
    row = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, row[0] = row[0], i
        for j in range(1, len(h) + 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return row[len(h)] / len(r)


@pytest.fixture(scope="module", autouse=True)
def medasr_loadable():
    if not transcribe_module.medasr_available():
        pytest.skip('MedASR extra not installed: pip install -e ".[medasr]"')
    try:
        transcribe_module._get_pipeline(
            transcribe_module.asr_model_source(SETTINGS), SETTINGS.backend == "gpu"
        )
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"MedASR not loadable (gated? run `hf auth login`): {e}")


def test_sample_is_transcribed_close_to_what_was_said():
    result = transcribe(SAMPLE, SETTINGS)
    assert result["status"] == "success", result
    assert "</s>" not in result["transcript"]
    assert result["audio_duration_seconds"] == pytest.approx(16.1, abs=0.1)
    assert _wer(REFERENCE, result["transcript"]) < 0.3, result["transcript"]


def test_silence_is_an_error_without_transcript(tmp_path):
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(array.array("h", [0] * 48000).tobytes())
    result = transcribe(path, SETTINGS)
    assert result["error_code"] == "empty_transcript", result
    assert "transcript" not in result
