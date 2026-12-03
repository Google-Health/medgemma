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

"""The agent wiring, without loading a model: tools registered, prompt rules, Chat.send."""

import inspect

import litert_lm
import pytest

from medgemma_edge import agent as agent_module
from medgemma_edge import guideline_index
from medgemma_edge.agent import SYSTEM_PROMPT, Chat, ToolCall, Turn
from medgemma_edge.config import Settings
from medgemma_edge.tools import TOOLS
from medgemma_edge.tools import guidelines as guidelines_module
from medgemma_edge.tools.common import ANSWER_DISCLAIMER


def test_four_tools_are_registered_with_valid_schemas():
    names = [
        litert_lm.tool_from_function(t).get_tool_description()["function"]["name"] for t in TOOLS
    ]
    assert names == [
        "calculate_bmi",
        "calculate_egfr",
        "check_general_wellbeing",
        "search_guidelines",
    ]


def test_tool_schemas_have_typed_parameters():
    """LiteRT-LM infers the schema from type hints; a stringified hint would silently become
    "string" and the model would send booleans as text."""
    for tool in TOOLS:
        properties = litert_lm.tool_from_function(tool).get_tool_description()["function"][
            "parameters"
        ]["properties"]
        for name, prop in properties.items():
            assert prop["type"] in {"number", "integer", "boolean", "string"}, (tool.__name__, name)
            assert "description" in prop, (tool.__name__, name)
    wellbeing = litert_lm.tool_from_function(TOOLS[2]).get_tool_description()
    assert wellbeing["function"]["parameters"]["properties"]["short_sleep"]["type"] == "boolean"


def test_search_guidelines_schema_names_no_corpus_id():
    """Verify the ``corpus`` schema description omits concrete corpus IDs.

    The ``corpus`` description is passed directly into the tool schema: a corpus
    ID named there may be requested even when only another index is loaded,
    causing an "unknown corpus" retry.
    """
    schema = litert_lm.tool_from_function(guidelines_module.search_guidelines)
    corpus = schema.get_tool_description()["function"]["parameters"]["properties"]["corpus"]
    assert '"all"' in corpus["description"]
    assert "asha_hbyc" not in corpus["description"]


def test_system_prompt_names_every_tool_and_the_disclaimer():
    for tool in TOOLS:
        assert tool.__name__ in SYSTEM_PROMPT
    assert ANSWER_DISCLAIMER in SYSTEM_PROMPT
    assert "Never recommend drug doses" in SYSTEM_PROMPT
    assert "Research use only" in SYSTEM_PROMPT


class FakeConversation:
    """Stands in for litert_lm.Conversation: calls one tool through the handler, then streams."""

    def __init__(self, handler, tools=()):
        self.handler = handler
        self.tools = tuple(tools)
        self.sent = []
        self.closed = False

    def send_message_async(self, message):
        self.sent.append(message)
        self.handler.approve_tool_call(
            {
                "function": {
                    "name": "calculate_bmi",
                    "arguments": {"weight_kg": 70, "height_cm": 175},
                }
            }
        )
        self.handler.process_tool_response({"bmi": 22.9})
        yield litert_lm.Message.model(litert_lm.Contents.of("BMI is "))
        yield litert_lm.Message.model(litert_lm.Contents.of("22.9."))

    def close(self):
        self.closed = True


@pytest.fixture
def fake_chat(monkeypatch):
    created = {}

    def fake_open_conversation(engine, settings, *, system_prompt, tools, tool_event_handler):
        assert system_prompt == SYSTEM_PROMPT
        assert [t.__name__ for t in tools] == [t.__name__ for t in TOOLS]
        assert (
            litert_lm.tool_from_function(tools[-1]).get_tool_description()
            == litert_lm.tool_from_function(TOOLS[-1]).get_tool_description()
        )
        created["conversation"] = FakeConversation(tool_event_handler, tools=tools)
        return created["conversation"]

    monkeypatch.setattr(agent_module, "open_conversation", fake_open_conversation)
    chat = Chat(engine=object(), settings=Settings())
    return chat, created["conversation"]


def test_send_returns_text_and_recorded_tool_calls(fake_chat):
    chat, _ = fake_chat
    chunks = []
    turn = chat.send("BMI for 70 kg and 175 cm?", on_text=chunks.append)

    assert isinstance(turn, Turn)
    assert turn.text == "BMI is 22.9."
    assert chunks == ["BMI is ", "22.9."]
    assert turn.tool_calls == [
        ToolCall(
            name="calculate_bmi", args={"weight_kg": 70, "height_cm": 175}, result={"bmi": 22.9}
        )
    ]


def test_each_turn_reports_only_its_own_tool_calls(fake_chat):
    chat, _ = fake_chat
    chat.send("first")
    second = chat.send("second")
    assert len(second.tool_calls) == 1


def test_image_is_attached_to_the_message(fake_chat):
    chat, conversation = fake_chat
    chat.send("look", image="cxr.jpg")
    contents = conversation.sent[0]
    kinds = [type(c).__name__ for c in contents]
    assert kinds == ["Text", "ImageFile"]


def test_send_takes_no_audio():
    """Speech goes through MedASR (transcribe.py); Chat.send accepts text and images, not audio."""
    assert "audio" not in inspect.signature(Chat.send).parameters
    assert "audio" not in SYSTEM_PROMPT.lower()


def test_close_closes_the_conversation(fake_chat):
    chat, conversation = fake_chat
    chat.close()
    assert conversation.closed


def test_chat_propagates_settings_to_search_guidelines(tmp_path, monkeypatch):
    captured = {}

    def fake_open_conversation(engine, settings, *, system_prompt, tools, tool_event_handler):
        captured["tools"] = tuple(tools)
        return FakeConversation(tool_event_handler, tools=tools)

    def fake_make_embedder(settings):
        captured["embedder_settings"] = settings

        class FakeEmbedder:
            def compute_embedding(self, text, options=None):
                class R:
                    embedding = [0.0] * 768

                return R()

        return FakeEmbedder()

    monkeypatch.setattr(guideline_index, "make_embedder", lambda s: object())
    monkeypatch.setattr(guideline_index, "embed_text", lambda e, t: [1.0] + [0.0] * 767)
    guideline_index.write_pdf_index(
        tmp_path / "mini.sqlite",
        [(15, "Synthetic propagation passage.")],
        metadata=guideline_index.CorpusMetadata(corpus_id="mini", title="Mini Protocol"),
        settings=Settings(),
    )

    guidelines_module.clear_caches()
    monkeypatch.setattr(agent_module, "open_conversation", fake_open_conversation)
    monkeypatch.setattr(guidelines_module, "make_embedder", fake_make_embedder)

    custom_settings = Settings(
        embed_model_path="/offline/custom_embedder.litertlm",
        guideline_dir=str(tmp_path),
        backend="gpu",
    )
    try:
        Chat(engine=object(), settings=custom_settings)

        bound_search = next(t for t in captured["tools"] if t.__name__ == "search_guidelines")
        result = bound_search("synthetic propagation")
        assert result["results"] == []
        assert captured["embedder_settings"] == custom_settings
    finally:
        guidelines_module.clear_caches()
