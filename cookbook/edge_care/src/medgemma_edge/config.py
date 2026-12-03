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

"""Configuration for the on-device agent: a few environment variables, read once.

MODEL
-----
MedGemma 2 E4B: https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm

A LiteRT-LM bundle (``.litertlm``) of a 4B-effective-parameter medical model that runs on
phones, laptops and single-board computers. The model is named in ONE place: ``MODEL_REPO``
and ``DEFAULT_MODEL_FILE`` below, overridable with ``EDGE_MODEL_REPO`` / ``EDGE_MODEL_FILE``
(or ``EDGE_MODEL_PATH`` for a local bundle). Other modules read the model selection from
``Settings`` rather than hardcoding it.

EMBEDDER (guideline search)
---------------------------
Guideline passages are retrieved by cosine similarity of EmbeddingGemma 2 embeddings, also
run in-process by LiteRT-LM: https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm
(165 MB). Local indexes built by ``scripts/build_guideline_index.py`` are tied to this embedder
file; change the embedder and you must re-embed them.

SPEECH RECOGNITION (optional ``[medasr]`` extra)
-------------------------------------------------
Dictation is transcribed by MedASR (https://huggingface.co/google/medasr, English only, gated
under the Health AI Developer Foundations terms of use), run by ``transcribe.py`` through the
Hugging Face ``transformers`` pipeline. In the reference workflow, a person reviews and edits
the draft transcript before passing text to ``Chat.send``; audio is not sent directly to the LLM.

Environment variables (all optional; also read from a ``.env`` file in the working dir):
  EDGE_MODEL_REPO              HF repo to download from        (default: MedGemma 2 E4B)
  EDGE_MODEL_FILE              file inside that repo           (default: medgemma-2-e4b-it.litertlm)
  EDGE_MODEL_PATH              local .litertlm path; skips the download
  EDGE_EMBED_MODEL_REPO        embedder repo                   (default: EmbeddingGemma 2 270M)
  EDGE_EMBED_MODEL_FILE        file inside that repo
  EDGE_EMBED_MODEL_PATH        local embedder .litertlm path; skips the download
  EDGE_ASR_MODEL_REPO          speech recognition repo         (default: google/medasr)
  EDGE_ASR_MODEL_PATH          local MedASR directory; skips the download
  EDGE_BACKEND                 cpu | gpu                       (default: cpu)
  EDGE_THINKING_BUDGET         reasoning tokens (0 = off; 512 chat/ask, 0 extract/mdt)
  EDGE_MAX_OUTPUT_TOKENS       cap on answer length            (default: 2048 for chat/ask/extract, 4096 for mdt)
  EDGE_MAX_NUM_TOKENS          context window for engine       (default: 4096 for chat/ask/extract, 8192 for mdt)
  EDGE_MDT_PATH                checkout root of Google-Health/medical-data-toolkit
  EDGE_MDT_CODING_CONFIG       optional YAML with LOINC/SNOMED KB paths for `mdt`
  EDGE_MDT_DPI                 DPI for rendering PDF pages for `mdt` (default: 300)
  EDGE_MDT_MAX_PAGES           maximum PDF pages for `mdt`     (default: 10)
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MODEL_REPO = "litert-community/medgemma-2-e4b-it-litert-lm"
# The repo ships several bundles; this one runs on CPU and GPU on Android, iOS and desktop.
# The "-gpu.litertlm" bundle is the Web/WebGPU build.
DEFAULT_MODEL_FILE = "medgemma-2-e4b-it.litertlm"

EMBED_MODEL_REPO = "litert-community/embeddinggemma-2-text-270m-litert-lm"
EMBED_MODEL_FILE = "embeddinggemma-2-text-270m.litertlm"

# Speech recognition for dictation (optional [medasr] extra; transformers, not LiteRT-LM).
ASR_MODEL_REPO = "google/medasr"

BACKENDS = ("cpu", "gpu")

# Default reasoning token budget for tool-calling commands (`chat`, `ask`).
DEFAULT_CHAT_THINKING_BUDGET = 512


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings; build with ``Settings.from_env()``.

    Attributes:
        model_repo: Hugging Face repository ID for the generative LLM bundle.
        model_file: Filename of the generative `.litertlm` bundle inside `model_repo`.
        model_path: Optional local filesystem path to a `.litertlm` bundle; skips download when set.
        embed_model_repo: Hugging Face repository ID for the guideline embedding bundle.
        embed_model_file: Filename of the embedding `.litertlm` bundle inside `embed_model_repo`.
        embed_model_path: Optional local filesystem path to the embedding bundle.
        guideline_dir: Optional directory containing downloaded PDFs and `.sqlite` guideline
            indexes; defaults to `~/.cache/medgemma_edge/guidelines`.
        asr_model_repo: Hugging Face repository ID of the speech recognition model (MedASR).
        asr_model_path: Optional local directory holding a MedASR copy; skips the download.
        backend: Hardware execution backend (`"cpu"` or `"gpu"`).
        thinking_budget: Token budget for reasoning before answering (``0`` disables thinking;
            defaults to ``0`` in ``Settings`` and for ``extract``/``mdt``; pass
            ``DEFAULT_CHAT_THINKING_BUDGET`` (``512``) when constructing ``Settings`` for
            ``chat``/``ask``).
        max_output_tokens: Maximum number of generated tokens per response (defaults to ``2048``
            for ``chat``/``ask``/``extract``; pass ``4096`` when constructing ``Settings`` for
            ``mdt``).
        max_num_tokens: Maximum context window size passed to the LiteRT-LM engine (defaults to
            ``4096`` for ``chat``/``ask``/``extract``; pass ``8192`` when constructing
            ``Settings`` for ``mdt``).
        mdt_path: Optional filesystem path to a checkout of `Google-Health/medical-data-toolkit`.
        mdt_coding_config: Optional path to a YAML file with LOINC/SNOMED knowledge-base paths.
        mdt_max_pages: Maximum number of PDF pages rendered for the `mdt` pipeline.
        mdt_dpi: DPI for rendering PDF pages for the `mdt` pipeline (must be > 0).
    """

    model_repo: str = MODEL_REPO
    model_file: str = DEFAULT_MODEL_FILE
    model_path: str | None = None
    embed_model_repo: str = EMBED_MODEL_REPO
    embed_model_file: str = EMBED_MODEL_FILE
    embed_model_path: str | None = None
    guideline_dir: str | None = None
    asr_model_repo: str = ASR_MODEL_REPO
    asr_model_path: str | None = None
    backend: str = "cpu"
    thinking_budget: int = 0
    max_output_tokens: int = 2048
    max_num_tokens: int = 4096
    mdt_path: str | None = None
    mdt_coding_config: str | None = None
    mdt_max_pages: int = 10
    mdt_dpi: int = 300

    def __post_init__(self) -> None:
        """Validates hardware backend, token limits, page limits, and DPI bounds."""
        if self.backend not in BACKENDS:
            raise ValueError(f"EDGE_BACKEND={self.backend!r} is not one of {BACKENDS}")
        if self.thinking_budget < 0:
            raise ValueError(f"EDGE_THINKING_BUDGET must be >= 0, got {self.thinking_budget}")
        if self.max_num_tokens < 1:
            raise ValueError(
                f"EDGE_MAX_NUM_TOKENS must be >= 1, got {self.max_num_tokens}"
            )
        if self.max_output_tokens < 1:
            raise ValueError(
                f"EDGE_MAX_OUTPUT_TOKENS must be >= 1, got {self.max_output_tokens}"
            )
        if self.max_output_tokens > self.max_num_tokens:
            raise ValueError(
                f"EDGE_MAX_OUTPUT_TOKENS ({self.max_output_tokens}) must be <= "
                f"EDGE_MAX_NUM_TOKENS ({self.max_num_tokens})"
            )
        if self.mdt_max_pages < 1:
            raise ValueError(f"EDGE_MDT_MAX_PAGES must be >= 1, got {self.mdt_max_pages}")
        if self.mdt_dpi <= 0:
            raise ValueError(f"EDGE_MDT_DPI must be > 0, got {self.mdt_dpi}")

    @classmethod
    def load_env(cls) -> Mapping[str, str]:
        """Return the local ``.env`` file overlaid by ``os.environ``."""
        return {**_read_dotenv(Path(".env")), **os.environ}

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read settings from ``env`` (default: a ``.env`` file overlaid by ``os.environ``).

        Args:
            env: Optional mapping of environment variables. When ``None``, reads a local
                ``.env`` file overlaid by ``os.environ``.

        Returns:
            A populated ``Settings`` instance.
        """
        if env is None:
            env = cls.load_env()
        return cls(
            model_repo=env.get("EDGE_MODEL_REPO", MODEL_REPO),
            model_file=env.get("EDGE_MODEL_FILE", DEFAULT_MODEL_FILE),
            model_path=env.get("EDGE_MODEL_PATH") or None,
            embed_model_repo=env.get("EDGE_EMBED_MODEL_REPO", EMBED_MODEL_REPO),
            embed_model_file=env.get("EDGE_EMBED_MODEL_FILE", EMBED_MODEL_FILE),
            embed_model_path=env.get("EDGE_EMBED_MODEL_PATH") or None,
            guideline_dir=env.get("EDGE_GUIDELINE_DIR") or None,
            asr_model_repo=env.get("EDGE_ASR_MODEL_REPO", ASR_MODEL_REPO),
            asr_model_path=env.get("EDGE_ASR_MODEL_PATH") or None,
            backend=env.get("EDGE_BACKEND", "cpu").lower(),
            thinking_budget=int(env.get("EDGE_THINKING_BUDGET", "0")),
            max_output_tokens=int(env.get("EDGE_MAX_OUTPUT_TOKENS", "2048")),
            max_num_tokens=int(env.get("EDGE_MAX_NUM_TOKENS", "4096")),
            mdt_path=env.get("EDGE_MDT_PATH") or None,
            mdt_coding_config=env.get("EDGE_MDT_CODING_CONFIG") or None,
            mdt_dpi=int(env.get("EDGE_MDT_DPI", "300")),
            mdt_max_pages=int(env.get("EDGE_MDT_MAX_PAGES", "10")),
        )


def _read_dotenv(path: Path) -> dict[str, str]:
    """Parse ``KEY=value`` lines from ``path`` without external dependencies.

    Args:
        path: Path to the ``.env`` file.

    Returns:
        Dictionary of parsed key-value pairs, or an empty dict if ``path`` does not exist.
    """
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values
