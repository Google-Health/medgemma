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

"""Document extraction plumbing, without a model: prompt/schema, JSON parsing, PDF branch."""

import json
import shutil

import pytest

from medgemma_edge import documents
from medgemma_edge.config import Settings
from medgemma_edge.documents import (
    DOCUMENT_PROMPT,
    DOCUMENT_SCHEMA,
    IMAGE_SUFFIXES,
    MAX_RENDER_SIDE_PX,
    _bounded_render_scale,
    extract_document,
    parse_json_reply,
    render_pdf_page,
)

DOCS = documents.Path(__file__).resolve().parents[1] / "data" / "documents"


def test_prompt_embeds_the_schema_and_the_rules():
    for key in ("document_type", "issuer", "patient", "dates", "entries", "free_text_notes"):
        assert f'"{key}"' in DOCUMENT_PROMPT
    assert set(DOCUMENT_SCHEMA["patient"]) == {"name", "identifier", "dob", "sex"}
    assert isinstance(IMAGE_SUFFIXES, frozenset)
    assert "exactly as printed" in DOCUMENT_PROMPT
    assert "null" in DOCUMENT_PROMPT
    assert "no code fences" in DOCUMENT_PROMPT


def test_sample_documents_are_bundled():
    for stem in (
        "health_card_1001",
        "referral_slip_1001",
        "vaccination_card_1001",
        "tb_treatment_card_1001",
    ):
        assert (DOCS / f"{stem}.pdf").is_file()
        assert (DOCS / f"{stem}.png").is_file()
    assert (DOCS / "sample_lab_report.pdf").is_file()
    assert (DOCS / "mixed_records_1001.pdf").is_file()


@pytest.mark.parametrize(
    "reply",
    [
        '{"document_type": "health card", "patient": {"name": "A"}}',
        '```json\n{"document_type": "health card", "patient": {"name": "A"}}\n```',
        '  ```\n{"document_type": "health card", "patient": {"name": "A"}}```  ',
    ],
)
def test_parse_accepts_plain_and_fenced_json(reply):
    record = parse_json_reply(reply)
    assert record["ok"] is True
    assert record["document_type"] == "health card"
    assert record["patient"] == {"name": "A"}


@pytest.mark.parametrize("reply", ["Sorry, I cannot read this.", "[1, 2, 3]", "{not json"])
def test_parse_failure_keeps_the_raw_text(reply):
    record = parse_json_reply(reply)
    assert record == {"ok": False, "raw": reply}


class FakeConversation:
    def __init__(self, reply):
        self.reply = reply
        self.sent = None
        self.closed = False

    def send_message(self, message):
        self.sent = message
        return self.reply

    def close(self):
        self.closed = True


def test_extract_document_sends_prompt_and_image_and_parses(monkeypatch):
    fake = FakeConversation(json.dumps({"document_type": "referral slip", "entries": []}))

    def fake_open_conversation(
        engine, settings, *, system_prompt, tools=(), tool_event_handler=None
    ):
        assert "never add information" in system_prompt
        assert tools == ()
        return fake

    monkeypatch.setattr(documents, "open_conversation", fake_open_conversation)
    record = extract_document(object(), Settings(), DOCS / "referral_slip_1001.png")

    kinds = [type(c).__name__ for c in fake.sent]
    assert kinds == ["Text", "ImageFile"]
    assert str(fake.sent[0]) == DOCUMENT_PROMPT
    assert record["ok"] is True
    assert record["document_type"] == "referral slip"
    assert record["source_file"].endswith("referral_slip_1001.png")
    assert fake.closed


def test_unsupported_suffix_is_rejected(tmp_path):
    bad = tmp_path / "scan.webp"
    bad.write_bytes(b"")
    with pytest.raises(ValueError, match="PNG/JPEG"):
        extract_document(object(), Settings(), bad)


def test_pdf_rendering_validates_page_bounds_and_cleans_up(monkeypatch):
    pytest.importorskip(
        "pypdfium2", reason="PDF extra not installed; the error path is tested below"
    )
    pytest.importorskip("PIL", reason="Pillow not installed; the error path is tested below")

    pdf_path = DOCS / "health_card_1001.pdf"
    png = render_pdf_page(pdf_path, page=1)
    try:
        assert png.suffix == ".png" and png.stat().st_size > 10_000
    finally:
        shutil.rmtree(png.parent, ignore_errors=True)

    for bad_page in (0, -1, 2):
        with pytest.raises(ValueError, match="between 1 and 1"):
            render_pdf_page(pdf_path, page=bad_page)

    rendered_paths = []
    real_render = documents.render_pdf_page

    def tracking_render(path, page=1, dpi=150):
        out = real_render(path, page=page, dpi=dpi)
        rendered_paths.append(out)
        return out

    fake = FakeConversation(json.dumps({"document_type": "health card", "entries": []}))
    monkeypatch.setattr(documents, "render_pdf_page", tracking_render)
    monkeypatch.setattr(
        documents,
        "open_conversation",
        lambda engine, settings, *, system_prompt, tools=(), tool_event_handler=None: fake,
    )
    record = extract_document(object(), Settings(), pdf_path)
    assert record["ok"] is True
    assert len(rendered_paths) == 1
    assert not rendered_paths[0].exists()
    assert not rendered_paths[0].parent.exists()


def test_pdf_without_extra_gives_a_clear_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_pdfium(name, *args, **kwargs):
        if name == "pypdfium2":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pdfium)
    with pytest.raises(RuntimeError, match=r"medgemma-edge\[pdf\]"):
        render_pdf_page(DOCS / "health_card_1001.pdf")


def test_bounded_render_scale_normal_capped_and_invalid():
    class _FakePage:
        def __init__(self, width_pt: float, height_pt: float) -> None:
            self._size = (width_pt, height_pt)

        def get_size(self) -> tuple[float, float]:
            return self._size

    # Standard US Letter (612 x 792 pt) at 300 DPI -> 2550 x 3300 px (uncapped).
    letter = _FakePage(612.0, 792.0)
    assert _bounded_render_scale(letter, 300) == pytest.approx(300 / 72)

    # Oversized poster /MediaBox (14400 x 14400 pt) at 300 DPI -> capped to MAX_RENDER_SIDE_PX.
    poster = _FakePage(14400.0, 14400.0)
    scale = _bounded_render_scale(poster, 300)
    assert scale == pytest.approx(MAX_RENDER_SIDE_PX / 14400.0)
    assert round(14400.0 * scale) == MAX_RENDER_SIDE_PX

    # Non-positive DPI rejected.
    for bad_dpi in (0, -72):
        with pytest.raises(ValueError, match="dpi must be > 0"):
            _bounded_render_scale(letter, bad_dpi)
