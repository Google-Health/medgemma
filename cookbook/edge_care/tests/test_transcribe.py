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

"""MedASR transcription without the model: a fake pipeline stands in for transformers.

No torch, transformers, network or model download is needed; WAV files are written with the
standard-library ``wave`` module.
"""

import array
import wave
from pathlib import Path

import pytest

from medgemma_edge import __main__ as cli
from medgemma_edge import transcribe as transcribe_module
from medgemma_edge.config import ASR_MODEL_REPO, Settings
from medgemma_edge.tools.common import TOOL_DISCLAIMER
from medgemma_edge.transcribe import read_wav, transcribe

SPOKEN = "Patient reports a cough for three weeks and night sweats."


def write_wav(path: Path, *, seconds: float = 3.0, rate: int = 16000, channels: int = 1) -> Path:
    """Write a 16-bit PCM WAV of a quiet ramp, so the samples are not all zero."""
    frames = int(seconds * rate)
    samples = array.array("h", ((i % 200) - 100 for i in range(frames * channels)))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return path


class FakeTokenizer:
    all_special_tokens = ["</s>", "<s>", "<unk>", "<pad>"]


class FakePipeline:
    """Stands in for the transformers ASR pipeline; records what it was given."""

    def __init__(self, text=SPOKEN + "</s>", error=None):
        self.text = text
        self.error = error
        self.calls = []
        self.tokenizer = FakeTokenizer()

    def __call__(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))
        if self.error:
            raise self.error
        return {"text": self.text}


@pytest.fixture
def fake_medasr(monkeypatch):
    """MedASR 'installed' with a fake pipeline; returns the pipeline and the load calls."""
    pipe = FakePipeline()
    loads = []

    def fake_get_pipeline(model, use_gpu):
        loads.append((model, use_gpu))
        return pipe

    monkeypatch.setattr(transcribe_module, "medasr_available", lambda: True)
    monkeypatch.setattr(transcribe_module, "_get_pipeline", fake_get_pipeline)
    # numpy comes with the [medasr] extra; the fake pipeline takes a plain list instead.
    monkeypatch.setattr(transcribe_module, "_as_float_array", lambda s: [x / 32768 for x in s])
    return pipe, loads


def assert_error(result, code):
    assert result["status"] == "error", result
    assert result["error_code"] == code, result
    assert result["error"]
    assert "transcript" not in result
    assert "No transcript was produced" in result["note"]
    assert result["disclaimer"] == TOOL_DISCLAIMER
    return result


# ---- success -------------------------------------------------------------------------------


@pytest.mark.usefixtures("fake_medasr")
def test_success_returns_the_medasr_transcript(tmp_path):
    path = write_wav(tmp_path / "dictation.wav")
    result = transcribe(path, Settings())
    assert result["status"] == "success"
    assert result["transcript"] == SPOKEN  # special tokens stripped
    assert result["model"] == ASR_MODEL_REPO == "google/medasr"
    assert result["language"] == "en"
    assert result["audio_duration_seconds"] == 3.0
    assert result["audio_path"] == str(path)
    assert "may contain recognition errors" in result["note"]
    assert "confirm" in result["note"]
    assert result["disclaimer"] == TOOL_DISCLAIMER


def test_pipeline_gets_16k_samples_and_model_card_chunking(tmp_path, fake_medasr):
    pipe, loads = fake_medasr
    transcribe(write_wav(tmp_path / "a.wav"), Settings())
    ((inputs, kwargs),) = pipe.calls
    assert inputs["sampling_rate"] == 16000
    assert len(inputs["raw"]) == 48000
    assert all(-1.0 <= x < 1.0 for x in inputs["raw"])
    assert kwargs == {"chunk_length_s": 20, "stride_length_s": 2}
    assert loads == [("google/medasr", False)]


def test_configured_repo_local_path_and_gpu_are_used(tmp_path, fake_medasr):
    _, loads = fake_medasr
    path = write_wav(tmp_path / "a.wav")
    transcribe(path, Settings(asr_model_repo="org/medasr-finetuned"))
    result = transcribe(path, Settings(asr_model_path="/models/medasr", backend="gpu"))
    assert loads == [("org/medasr-finetuned", False), ("/models/medasr", True)]
    assert result["model"] == "/models/medasr"


@pytest.mark.usefixtures("fake_medasr")
def test_regional_english_tag_is_accepted(tmp_path):
    result = transcribe(write_wav(tmp_path / "a.wav"), Settings(), language="en-IN")
    assert result["status"] == "success"


# ---- input errors: no transcript, pipeline not called ----------------------------------------


def test_non_english_is_rejected(tmp_path, fake_medasr):
    pipe, _ = fake_medasr
    assert_error(
        transcribe(write_wav(tmp_path / "a.wav"), Settings(), "hi"), "unsupported_language"
    )
    assert not pipe.calls


@pytest.mark.usefixtures("fake_medasr")
def test_missing_file(tmp_path):
    assert_error(transcribe(tmp_path / "nope.wav", Settings()), "file_not_found")


@pytest.mark.usefixtures("fake_medasr")
def test_non_wav_extension(tmp_path):
    path = tmp_path / "a.mp3"
    path.write_bytes(b"ID3" + bytes(100))
    result = assert_error(transcribe(path, Settings()), "unsupported_format")
    assert "ffmpeg" in result["hint"]


def test_corrupt_wav(tmp_path, fake_medasr):
    pipe, _ = fake_medasr
    path = tmp_path / "junk.wav"
    path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk" + bytes(range(256)))
    assert_error(transcribe(path, Settings()), "unsupported_format")
    assert not pipe.calls


@pytest.mark.parametrize(
    ("rate", "channels", "detail"),
    [(44100, 1, "44100 Hz"), (8000, 1, "8000 Hz"), (16000, 2, "2 channel(s)")],
)
def test_wrong_rate_or_stereo_is_rejected(tmp_path, fake_medasr, rate, channels, detail):
    pipe, _ = fake_medasr
    path = write_wav(tmp_path / "a.wav", seconds=0.5, rate=rate, channels=channels)
    result = assert_error(transcribe(path, Settings()), "unsupported_wav_format")
    assert detail in result["error"]
    assert "-ar 16000" in result["hint"]
    assert not pipe.calls


@pytest.mark.usefixtures("fake_medasr")
def test_empty_wav(tmp_path):
    assert_error(transcribe(write_wav(tmp_path / "a.wav", seconds=0), Settings()), "audio_empty")


# ---- MedASR errors -----------------------------------------------------------------------------


def test_missing_extra_gives_install_message(tmp_path, monkeypatch):
    def must_not_load(*_):
        raise AssertionError("pipeline must not load without the extra")

    monkeypatch.setattr(transcribe_module, "medasr_available", lambda: False)
    monkeypatch.setattr(transcribe_module, "_get_pipeline", must_not_load)
    result = assert_error(
        transcribe(write_wav(tmp_path / "a.wav"), Settings()), "medasr_not_installed"
    )
    assert ".[medasr]" in result["hint"]


@pytest.mark.usefixtures("fake_medasr")
def test_load_failure_explains_the_gated_model(tmp_path, monkeypatch):
    def gated(*_):
        raise OSError("401 Client Error: gated repo")

    monkeypatch.setattr(transcribe_module, "_get_pipeline", gated)
    result = assert_error(
        transcribe(write_wav(tmp_path / "a.wav"), Settings()), "medasr_load_failed"
    )
    assert "hf auth login" in result["hint"]
    assert "Health AI Developer Foundations" in result["hint"]


def test_inference_failure(tmp_path, fake_medasr):
    pipe, _ = fake_medasr
    pipe.error = RuntimeError("out of memory")
    assert_error(transcribe(write_wav(tmp_path / "a.wav"), Settings()), "transcription_failed")


@pytest.mark.parametrize("text", ["", "</s>", "  <pad> . ", None])
def test_empty_output_is_an_error_not_a_guess(tmp_path, fake_medasr, text):
    pipe, _ = fake_medasr
    pipe.text = text
    result = assert_error(transcribe(write_wav(tmp_path / "a.wav"), Settings()), "empty_transcript")
    assert result["audio_duration_seconds"] == 3.0


# ---- helpers -------------------------------------------------------------------------------


def test_read_wav_returns_the_written_samples(tmp_path):
    samples = read_wav(write_wav(tmp_path / "a.wav", seconds=0.01))
    assert list(samples) == [(i % 200) - 100 for i in range(160)]


def test_float_conversion_with_numpy():
    pytest.importorskip("numpy")
    converted = transcribe_module._as_float_array(array.array("h", [0, 16384, -32768]))
    assert str(converted.dtype) == "float32"
    assert converted.tolist() == [0.0, 0.5, -1.0]


def test_medasr_available_checks_torch_and_transformers(monkeypatch):
    monkeypatch.setattr(transcribe_module.importlib.util, "find_spec", lambda name: None)
    assert not transcribe_module.medasr_available()
    monkeypatch.setattr(transcribe_module.importlib.util, "find_spec", lambda name: object())
    assert transcribe_module.medasr_available()


def test_ensure_asr_model_uses_local_path_or_downloads(monkeypatch):
    import huggingface_hub

    seen = []
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda repo_id: seen.append(repo_id) or "/cache/x"
    )
    ensure = transcribe_module.ensure_asr_model
    assert ensure(Settings(asr_model_path="/models/medasr")) == "/models/medasr"
    assert not seen
    assert ensure(Settings()) == "/cache/x"
    assert seen == ["google/medasr"]


# ---- CLI ---------------------------------------------------------------------------------------


@pytest.mark.usefixtures("fake_medasr")
def test_cli_transcribe_prints_the_transcript_on_stdout(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["transcribe", str(write_wav(tmp_path / "a.wav"))])
    out, err = capsys.readouterr()
    assert out.strip() == SPOKEN
    assert "google/medasr" in err
    assert TOOL_DISCLAIMER in err


def test_cli_transcribe_failure_prints_nothing_on_stdout(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(transcribe_module, "medasr_available", lambda: False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["transcribe", str(write_wav(tmp_path / "a.wav"))])
    out, err = capsys.readouterr()
    assert exit_info.value.code == 1
    assert not out
    assert "medasr_not_installed" in err
    assert ".[medasr]" in err


def test_cli_download_medasr_failure_explains_the_terms(tmp_path, monkeypatch, capsys):
    from medgemma_edge import guideline_index, model

    def gated(settings):
        raise OSError("401 gated")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model, "ensure_model", lambda s: "/cache/llm")
    monkeypatch.setattr(model, "ensure_embed_model", lambda s: "/cache/embedder")
    monkeypatch.setattr(guideline_index, "ensure_guideline_indexes", lambda s: [])
    monkeypatch.setattr(transcribe_module, "ensure_asr_model", gated)
    with pytest.raises(SystemExit):
        cli.main(["download", "--medasr"])
    out, err = capsys.readouterr()
    assert out.split() == ["/cache/llm", "/cache/embedder"]
    assert "hf auth login" in err
    assert "health-ai-developer-foundations/terms" in err


def test_ask_has_no_audio_option():
    """Speech goes through `transcribe`; `ask` no longer accepts audio."""
    with pytest.raises(SystemExit):
        cli.main(["ask", "hello", "--audio", "x.wav"])
