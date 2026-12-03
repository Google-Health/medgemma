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

"""Settings: defaults are the config constants; env vars override; no network needed."""

from pathlib import Path

import pytest

from medgemma_edge import config
from medgemma_edge.config import (
    ASR_MODEL_REPO,
    DEFAULT_MODEL_FILE,
    EMBED_MODEL_FILE,
    EMBED_MODEL_REPO,
    MODEL_REPO,
    Settings,
)


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"EDGE_THINKING_BUDGET": "-1"}, "EDGE_THINKING_BUDGET"),
        ({"EDGE_MAX_NUM_TOKENS": "0"}, "EDGE_MAX_NUM_TOKENS"),
        ({"EDGE_MAX_NUM_TOKENS": "-1"}, "EDGE_MAX_NUM_TOKENS"),
        ({"EDGE_MAX_OUTPUT_TOKENS": "0"}, "EDGE_MAX_OUTPUT_TOKENS"),
        ({"EDGE_MAX_OUTPUT_TOKENS": "-1"}, "EDGE_MAX_OUTPUT_TOKENS"),
        (
            {"EDGE_MAX_NUM_TOKENS": "2048", "EDGE_MAX_OUTPUT_TOKENS": "4096"},
            "EDGE_MAX_OUTPUT_TOKENS",
        ),
    ],
)
def test_invalid_token_limits_are_rejected(env, match):
  """Test that invalid token limits are rejected."""
  with pytest.raises(ValueError, match=match):
    Settings.from_env(env=env)


def test_defaults_are_medgemma_2_e4b():
  settings = Settings.from_env(env={})
  assert (
      settings.model_repo
      == MODEL_REPO
      == "litert-community/medgemma-2-e4b-it-litert-lm"
  )
  assert (
      settings.model_file == DEFAULT_MODEL_FILE == "medgemma-2-e4b-it.litertlm"
  )
  assert settings.embed_model_repo == EMBED_MODEL_REPO
  assert settings.embed_model_file == EMBED_MODEL_FILE
  assert settings.guideline_dir is None
  assert settings.backend == "cpu"
  assert settings.thinking_budget == 0
  assert settings.mdt_dpi == 300
  assert settings.max_output_tokens == 2048
  assert settings.max_num_tokens == 4096


def test_speech_recognition_defaults_to_medasr_and_is_overridable():
  assert (
      Settings.from_env(env={}).asr_model_repo
      == ASR_MODEL_REPO
      == "google/medasr"
  )
  assert Settings.from_env(env={}).asr_model_path is None
  settings = Settings.from_env(
      env={
          "EDGE_ASR_MODEL_REPO": "org/medasr-finetuned",
          "EDGE_ASR_MODEL_PATH": "/models/asr",
      }
  )
  assert settings.asr_model_repo == "org/medasr-finetuned"
  assert settings.asr_model_path == "/models/asr"


def test_model_repo_and_file_are_overridable_by_env():
  settings = Settings.from_env(
      env={
          "EDGE_MODEL_REPO": "org/other-litert-lm",
          "EDGE_MODEL_FILE": "other-gpu.litertlm",
      }
  )
  assert settings.model_repo == "org/other-litert-lm"
  assert settings.model_file == "other-gpu.litertlm"


def test_env_overrides():
  settings = Settings.from_env(
      env={
          "EDGE_MODEL_PATH": "/models/x.litertlm",
          "EDGE_GUIDELINE_DIR": "/tmp/guidelines",
          "EDGE_BACKEND": "GPU",
          "EDGE_THINKING_BUDGET": "256",
          "EDGE_MAX_OUTPUT_TOKENS": "512",
          "EDGE_MAX_NUM_TOKENS": "8192",
          "EDGE_MDT_PATH": "/opt/medical-data-toolkit",
          "EDGE_MDT_CODING_CONFIG": "/opt/config.yaml",
          "EDGE_MDT_DPI": "200",
          "EDGE_MDT_MAX_PAGES": "5",
      }
  )
  assert settings.model_path == "/models/x.litertlm"
  assert settings.guideline_dir == "/tmp/guidelines"
  assert settings.backend == "gpu"
  assert settings.thinking_budget == 256
  assert settings.max_output_tokens == 512
  assert settings.max_num_tokens == 8192
  assert settings.mdt_path == "/opt/medical-data-toolkit"
  assert settings.mdt_coding_config == "/opt/config.yaml"
  assert settings.mdt_dpi == 200
  assert settings.mdt_max_pages == 5


def test_invalid_mdt_max_pages_is_rejected():
  with pytest.raises(ValueError, match="EDGE_MDT_MAX_PAGES"):
    Settings.from_env(env={"EDGE_MDT_MAX_PAGES": "0"})


def test_invalid_mdt_dpi_is_rejected():
  for bad_dpi in ("0", "-1"):
    with pytest.raises(ValueError, match="EDGE_MDT_DPI"):
      Settings.from_env(env={"EDGE_MDT_DPI": bad_dpi})


def test_invalid_backend_is_rejected():
  with pytest.raises(ValueError, match="EDGE_BACKEND"):
    Settings.from_env(env={"EDGE_BACKEND": "tpu"})


def test_dotenv_file_is_read_but_environment_wins(tmp_path, monkeypatch):
  (tmp_path / ".env").write_text(
      'EDGE_BACKEND="gpu"\nEDGE_THINKING_BUDGET=64\n# comment\n'
  )
  monkeypatch.chdir(tmp_path)
  monkeypatch.delenv("EDGE_BACKEND", raising=False)
  monkeypatch.setenv("EDGE_THINKING_BUDGET", "0")
  settings = Settings.from_env()
  assert settings.backend == "gpu"
  assert settings.thinking_budget == 0


def test_env_example_lists_model_and_settings():
  example = (Path(config.__file__).parents[2] / ".env.example").read_text(
      encoding="utf-8"
  )
  assert MODEL_REPO in example
  assert DEFAULT_MODEL_FILE in example
  assert ASR_MODEL_REPO in example
  assert "EDGE_ASR_MODEL_PATH" in example
  assert "EDGE_GUIDELINE_DIR" in example


def test_ensure_model_uses_local_path_without_network():
  from medgemma_edge.model import ensure_model

  settings = Settings.from_env(env={"EDGE_MODEL_PATH": "/models/x.litertlm"})
  assert ensure_model(settings) == "/models/x.litertlm"


def test_ensure_model_downloads_repo_file(monkeypatch):
  from medgemma_edge import model

  seen = {}

  def fake_download(repo_id, filename):
    seen.update(repo_id=repo_id, filename=filename)
    return "/cache/" + filename

  monkeypatch.setattr(model, "hf_hub_download", fake_download)
  assert (
      model.ensure_model(Settings.from_env(env={}))
      == "/cache/" + DEFAULT_MODEL_FILE
  )
  assert seen == {"repo_id": MODEL_REPO, "filename": DEFAULT_MODEL_FILE}
