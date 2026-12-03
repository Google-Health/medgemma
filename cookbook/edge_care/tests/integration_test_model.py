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

"""End-to-end against the real model. Skipped unless EDGE_RUN_MODEL=1 (CPU, ~1-2 min).

EDGE_RUN_MODEL=1 pytest tests/integration_test_model.py
"""

import contextlib
import dataclasses
import os
from pathlib import Path

import pytest

from medgemma_edge import guideline_index
from medgemma_edge.agent import Chat
from medgemma_edge.config import DEFAULT_CHAT_THINKING_BUDGET, Settings
from medgemma_edge.documents import extract_document
from medgemma_edge.model import make_engine
from medgemma_edge.tools import guidelines

pytestmark = pytest.mark.skipif(
    os.environ.get("EDGE_RUN_MODEL") != "1", reason="set EDGE_RUN_MODEL=1 to run the model"
)
SETTINGS = Settings.from_env()
CHAT_SETTINGS = (
    SETTINGS
    if Settings.load_env().get("EDGE_THINKING_BUDGET")
    else dataclasses.replace(SETTINGS, thinking_budget=DEFAULT_CHAT_THINKING_BUDGET)
)


def _has_local_asha_index() -> bool:
    return (guideline_index.resolve_guideline_dir(SETTINGS) / "asha_hbyc.sqlite").is_file()


@pytest.fixture(scope="module")
def engine():
    engine = make_engine(SETTINGS)
    yield engine
    engine.close()


@pytest.fixture
def chat(engine):
    """A fresh conversation per test, so one prompt cannot influence the next."""
    chat = Chat(engine, CHAT_SETTINGS)
    yield chat
    chat.close()


def test_egfr_goes_through_the_calculator(chat):
    turn = chat.send("What is the eGFR of a 65-year-old man with creatinine 1.8 mg/dL?")
    names = [call.name for call in turn.tool_calls]
    assert "calculate_egfr" in names, turn
    assert "41.3" in turn.text, turn.text
    assert "DISCLAIMER" in turn.text


def test_general_wellbeing_goes_through_rule_table(chat):
    turn = chat.send(
        "A 38-year-old adult sleeps 5 hours a night, drinks very little water, and rarely eats "
        "fruits or vegetables. Run a general wellbeing check."
    )
    names = [call.name for call in turn.tool_calls]
    assert "check_general_wellbeing" in names, turn
    wellbeing_call = next(c for c in turn.tool_calls if c.name == "check_general_wellbeing")
    assert wellbeing_call.result["status"] == "NEEDS_ATTENTION"
    assert "DISCLAIMER" in turn.text


def test_document_extraction_returns_structured_json(engine):
    png = Path(__file__).resolve().parents[1] / "data" / "documents" / "health_card_1001.png"
    record = extract_document(engine, SETTINGS, png)
    assert record["ok"] is True, record
    assert record["patient"]["name"] == "Amara Osei"
    assert record["patient"]["identifier"] == "1001"
    assert len(record["entries"]) >= 4


def test_guideline_lookup_cites_synthetic_index(tmp_path, engine, request):
    """Verify full LLM + real EmbeddingGemma 2 retrieval end-to-end without handbook downloads."""
    guideline_index.write_pdf_index(
        tmp_path / "synth_protocol.sqlite",
        [
            (
                27,
                "Protocol Xylomed-7 loading schedule: administer 240 mg orally once daily "
                "for 3 days and repeat clinical review at 48 hours.",
            ),
            (
                28,
                "Protocol Xylomed-7 contraindications: withhold if systolic blood pressure is "
                "below 80 mmHg and refer immediately.",
            ),
        ],
        metadata=guideline_index.CorpusMetadata(
            corpus_id="synth_protocol",
            title="Synthetic Clinical Protocol",
            page_offset=10,
        ),
        settings=SETTINGS,
    )
    synth_settings = dataclasses.replace(CHAT_SETTINGS, guideline_dir=str(tmp_path))
    guidelines.clear_caches()
    request.addfinalizer(guidelines.clear_caches)
    with contextlib.closing(Chat(engine, synth_settings)) as synth_chat:
        turn = synth_chat.send(
            "According to the local clinical guidelines, what is the loading dose and follow-up "
            "interval for Protocol Xylomed-7?"
        )

    names = [call.name for call in turn.tool_calls]
    assert "search_guidelines" in names, turn
    guideline_call = next(call for call in turn.tool_calls if call.name == "search_guidelines")
    pages = [r["printed_page"] for r in guideline_call.result["results"]]
    assert 17 in pages, guideline_call.result
    assert "240" in turn.text and "17" in turn.text, turn.text
    assert "DISCLAIMER" in turn.text


@pytest.mark.skipif(
    not _has_local_asha_index(),
    reason="local asha_hbyc.sqlite not downloaded; run `python -m medgemma_edge download`",
)
def test_guideline_lookup_smoke_on_downloaded_asha_index(chat):
    turn = chat.send(
        "According to the ASHA handbook, what are the warning danger signs in a sick child?"
    )
    names = [call.name for call in turn.tool_calls]
    assert "search_guidelines" in names, turn
    guideline_call = next(call for call in turn.tool_calls if call.name == "search_guidelines")
    assert guideline_call.result["results"], guideline_call.result
    assert "printed_page" in guideline_call.result["results"][0]
    assert "DISCLAIMER" in turn.text
