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

"""The agent: one system prompt, four tools, one ``Chat`` class.

    engine = make_engine(settings)          # once per process (model load)
    chat = Chat(engine, settings)           # once per conversation
    turn = chat.send("BMI for 70 kg, 175 cm?")
    turn.text        -> the model's answer
    turn.tool_calls  -> [ToolCall(name="calculate_bmi", args={...}, result={...})]

LiteRT-LM runs the tool-calling loop itself (model asks -> Python function runs -> result
goes back to the model). ``_ToolRecorder`` is a LiteRT-LM ``ToolEventHandler`` that watches
that loop so callers, the CLI (``--verbose``) and the tests can see which tools ran.

WARNING: research and development only. Not a medical device; outputs must be checked by a
qualified health professional.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import litert_lm

from medgemma_edge.config import Settings
from medgemma_edge.model import open_conversation
from medgemma_edge.tools import TOOLS, make_search_guidelines, search_guidelines
from medgemma_edge.tools.common import ANSWER_DISCLAIMER

SYSTEM_PROMPT = (
    "You are an offline medical assistant running on a device at a community "
    "health post, supporting a health worker. Research use only.\n"
    "\n"
    "Rules:\n"
    "1. Call the matching tool FIRST, before writing any text, and report its result faithfully:\n"
    "   - check_general_wellbeing whenever an adult's everyday wellbeing or lifestyle habits "
    "(sleep, hydration, fruit/vegetable intake, physical activity, daily stress, meal regularity) "
    "are described: map what is reported onto the tool's boolean arguments (True only for gaps "
    "actually reported), then relay the status and guidance it returns.\n"
    "   - calculate_bmi / calculate_egfr for any BMI or kidney-function (eGFR) number.\n"
    "   - search_guidelines for what a guideline says (home-based young child care, nutrition, "
    "anaemia, fever, pneumonia and diarrhoea management from the ASHA HBYC handbook). Quote the "
    "most relevant returned passages verbatim (even if they answer only part of the question) "
    "and end every quoted point with its page in the form (p.<printed_page>). Only when results "
    "is empty, say the guidelines have no matching passage. Never answer guideline questions "
    "from memory.\n"
    "2. Never do the arithmetic or the general-wellbeing classification yourself: a number or a "
    "wellbeing status (NEEDS_ATTENTION/MODERATE_FOCUS/ON_TRACK) may only be stated after the "
    "matching tool has returned it. If a required value is missing, ask for it instead of "
    "guessing.\n"
    "3. Never recommend drug doses. Point to the quoted guideline page or to a clinician instead.\n"
    "4. For an image, describe only what is visible and say it is a preliminary description, not a "
    "radiology or laboratory report. For a lab-report photo, transcribe the printed table row by "
    "row in printed order, keeping each test name with the result, flag (e.g. L or H), unit and "
    "reference range on its own line exactly as printed; do not add reference ranges or "
    "interpretations of your own.\n"
    "5. Be brief: the first sentence is the answer or the wellbeing status. "
    "Use bullets for lists.\n"
    "6. End every answer with exactly this line:\n"
    f"{ANSWER_DISCLAIMER}\n"
)


@dataclass
class ToolCall:
    """One tool invocation the model made during a turn.

    Attributes:
        name: Name of the tool function that was invoked.
        args: Arguments dictionary passed by the model to the tool function.
        result: Return value produced by the tool function, or ``None`` before completion.
    """

    name: str
    args: dict[str, Any]
    result: Any = None


@dataclass
class Turn:
    """Response and recorded tool invocations from one ``Chat.send`` call.

    Attributes:
        text: Assistant reply text for the turn.
        tool_calls: Ordered list of ``ToolCall`` entries executed during the turn.
    """

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class _ToolRecorder(litert_lm.ToolEventHandler):  # type: ignore[misc]  # litert_lm is untyped
    """Records tool calls executed by LiteRT-LM without blocking or modifying them."""

    def __init__(self) -> None:
        """Initializes the recorder with an empty call list."""
        self.calls: list[ToolCall] = []

    def approve_tool_call(self, tool_call: dict[str, Any]) -> bool:
        """Records the tool invocation and approves execution.

        Args:
            tool_call: Tool-call payload from LiteRT-LM containing ``function.name`` and
                ``function.arguments``.

        Returns:
            ``True`` so LiteRT-LM proceeds with executing the tool.
        """
        function = tool_call.get("function", {})
        self.calls.append(ToolCall(function.get("name", ""), dict(function.get("arguments", {}))))
        return True

    def process_tool_response(self, tool_response: Any) -> Any:
        """Attaches ``tool_response`` to the most recent recorded ``ToolCall``.

        Args:
            tool_response: Value returned by the tool callable.

        Returns:
            Unmodified ``tool_response`` to pass back to the model.
        """
        if self.calls:
            self.calls[-1].result = tool_response
        return tool_response


class Chat:
    """A multi-turn conversation with the on-device model and its tools."""

    def __init__(self, engine: litert_lm.Engine, settings: Settings) -> None:
        """Initializes the conversation with the system prompt and bound tools.

        Args:
            engine: Loaded LiteRT-LM engine.
            settings: Runtime configuration settings (also propagated to ``search_guidelines``).
        """
        self._recorder = _ToolRecorder()
        bound_tools = [
            make_search_guidelines(settings) if tool is search_guidelines else tool
            for tool in TOOLS
        ]
        self._conversation = open_conversation(
            engine,
            settings,
            system_prompt=SYSTEM_PROMPT,
            tools=bound_tools,
            tool_event_handler=self._recorder,
        )

    def send(
        self,
        prompt: str,
        *,
        image: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Turn:
        """Send one user turn (optionally with an image file) and return the answer.

        The model takes text and images only. Speech is transcribed first by MedASR
        (``medgemma_edge.transcribe``); pass the human-reviewed transcript as ``prompt`` text.

        Args:
            prompt: User message text.
            image: Optional path to a JPEG or PNG image file to attach, or ``None``.
            on_text: Optional callback invoked with each streamed text chunk, or ``None``.

        Returns:
            A ``Turn`` containing the full reply text and any ``ToolCall`` records from this turn.
        """
        parts: list[Any] = [prompt]
        if image:
            parts.append(litert_lm.Content.ImageFile(image))
        message = litert_lm.Contents.of(*parts)

        start = len(self._recorder.calls)
        chunks: list[str] = []
        for chunk in self._conversation.send_message_async(message):
            text = str(chunk)
            if text:
                chunks.append(text)
                if on_text:
                    on_text(text)
        return Turn(text="".join(chunks).strip(), tool_calls=self._recorder.calls[start:])

    def close(self) -> None:
        """Closes the underlying LiteRT-LM conversation."""
        self._conversation.close()
