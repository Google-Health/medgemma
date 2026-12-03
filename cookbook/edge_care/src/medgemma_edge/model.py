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

"""Load the model and open conversations. This is the only module that imports LiteRT-LM.

Four steps, each one function:

  ensure_model(settings)  -> local path of the .litertlm bundle (downloads once, 4.69 GB)
  make_engine(settings)   -> litert_lm.Engine, the model loaded into this process
  open_conversation(...)  -> litert_lm.Conversation with a system prompt and Python tools
  make_embedder(settings) -> litert_lm.EmbeddingEngine (EmbeddingGemma 2) for guideline search

There is no server. The same runtime (LiteRT-LM) and model bundle format run on Android,
iOS, desktop and embedded Linux, illustrating the on-device execution pattern.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import litert_lm
from huggingface_hub import hf_hub_download

from medgemma_edge.config import Settings


def ensure_model(settings: Settings) -> str:
    """Return the local path of the model bundle, downloading it to the HF cache if needed.

    Args:
        settings: Runtime configuration specifying the model repository/file or local path.

    Returns:
        Filesystem path to the ``.litertlm`` model bundle.
    """
    if settings.model_path:
        return settings.model_path
    return hf_hub_download(repo_id=settings.model_repo, filename=settings.model_file)


def ensure_embed_model(settings: Settings) -> str:
    """Return the local path of the embedder bundle, downloading it if needed.

    Args:
        settings: Runtime configuration specifying the embedder repository/file or local path.

    Returns:
        Filesystem path to the ``.litertlm`` embedder bundle.
    """
    if settings.embed_model_path:
        return settings.embed_model_path
    return hf_hub_download(repo_id=settings.embed_model_repo, filename=settings.embed_model_file)


def _backend(settings: Settings) -> litert_lm.Backend:
    """Return the LiteRT-LM hardware backend instance for ``settings.backend``."""
    return litert_lm.Backend.GPU() if settings.backend == "gpu" else litert_lm.Backend.CPU()


def make_engine(settings: Settings) -> litert_lm.Engine:
    """Load the generative model into this process (~10-20 s cold on a laptop CPU).

    Args:
        settings: Runtime configuration for model resolution, backend, and context length.

    Returns:
        A loaded ``litert_lm.Engine`` instance with the vision executor enabled.
    """
    backend = _backend(settings)
    litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
    return litert_lm.Engine(
        ensure_model(settings),
        backend=backend,
        # The bundle also contains the vision encoder; it is only loaded when a backend is
        # named here. Without this line image prompts fail. No audio executor is loaded:
        # speech goes through MedASR (transcribe.py) and the model only sees the text.
        vision_backend=backend,
        max_num_tokens=settings.max_num_tokens,
    )


def open_conversation(
    engine: litert_lm.Engine,
    settings: Settings,
    *,
    system_prompt: str,
    tools: Sequence[Callable[..., Any]] = (),
    tool_event_handler: litert_lm.ToolEventHandler | None = None,
) -> litert_lm.Conversation:
    """Start a multi-turn conversation on ``engine``.

    ``tools`` are plain Python functions: LiteRT-LM derives their JSON schema from the type
    hints and the docstring's ``Args:`` section, lets the model call them, runs them, and
    feeds the result back - the same tool-calling loop you would get on-device in Kotlin
    or Swift.

    Args:
        engine: Loaded LiteRT-LM engine.
        settings: Runtime configuration for thinking budget and output token limit.
        system_prompt: System instruction seeded at the start of the conversation.
        tools: Python callables exposed to the model for tool calling.
        tool_event_handler: Optional ``ToolEventHandler`` to observe tool calls and responses,
            or ``None`` if no callback observation is needed.

    Returns:
        An initialized ``litert_lm.Conversation`` instance.
    """
    return engine.create_conversation(
        messages=[litert_lm.Message.system(system_prompt)],
        tools=list(tools),
        tool_event_handler=tool_event_handler,
        thinking_config=litert_lm.ThinkingConfig(
            enable_thinking=settings.thinking_budget > 0,
            thinking_token_budget=settings.thinking_budget,
        ),
        max_output_tokens=settings.max_output_tokens,
        # Greedy decoding reduces run-to-run variation in illustrative examples.
        sampler_config=litert_lm.SamplerConfig(top_k=1, temperature=0.0),
    )


def make_embedder(settings: Settings) -> litert_lm.EmbeddingEngine:
    """Load EmbeddingGemma 2 (~0.5 s); use it through ``embed_text``.

    Args:
        settings: Runtime configuration for embedder resolution and hardware backend.

    Returns:
        A loaded ``litert_lm.EmbeddingEngine`` instance.
    """
    litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
    return litert_lm.EmbeddingEngine(ensure_embed_model(settings), backend=_backend(settings))


# L2-normalised output (so a dot product is the cosine similarity); passages longer than the
# model's 1024-token window are embedded in pieces and averaged instead of failing.
EMBED_OPTIONS = litert_lm.EmbeddingOptions(
    normalize=True, input_overflow_strategy=litert_lm.InputOverflowStrategy.CHUNK_AND_AVERAGE
)


def embed_text(embedder: litert_lm.EmbeddingEngine, text: str) -> list[float]:
    """Compute a 768-dimensional L2-normalised EmbeddingGemma 2 vector for ``text``.

    Args:
        embedder: Loaded ``litert_lm.EmbeddingEngine`` instance.
        text: Input string (including its query or document instruction prefix).

    Returns:
        List of 768 floating-point values representing the L2-normalised embedding.
    """
    return list(embedder.compute_embedding(text, EMBED_OPTIONS).embedding)
