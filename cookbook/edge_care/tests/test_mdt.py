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

"""Unit tests for the Medical Data Toolkit (``mdt.py``) adapter without loading a model."""

import builtins
import enum
import json
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from medgemma_edge import __main__ as cli_main
from medgemma_edge import mdt as mdt_module
from medgemma_edge.config import Settings
from medgemma_edge.documents import render_pages
from medgemma_edge.mdt import (
    LiteRTLMClient,
    MdtUnavailableError,
    build_edge_standardizer,
    build_mapper_registry,
    compact_schema,
    load_mdt,
    process_document,
)
from medgemma_edge.tools.common import TOOL_DISCLAIMER

DOCS = Path(__file__).resolve().parents[1] / "data" / "documents"

CANNED_LAB_JSON = json.dumps(
    {
        "sample_collection_time": "2025-01-15T08:30:00Z",
        "patient": {
            "name": "John Doe",
            "identifiers": {"mr": "MRN-1001"},
            "dob": "1980-05-12",
            "gender": "Male",
        },
        "service_provider": {
            "name": "Regional Reference Laboratory",
            "identifiers": {"prn": "LAB-01"},
            "address": None,
            "contact": None,
        },
        "practitioner": None,
        "lab_tests": [
            {
                "core_analyte": "Glucose",
                "name": "Glucose, Fasting",
                "result": "142",
                "unit": "mg/dL",
                "specimen": "Serum",
                "method": None,
                "panel_name": "Metabolic Panel",
                "reference_range": [{"low": "70", "high": "99", "text": "70 - 99 mg/dL"}],
            },
            {
                "core_analyte": "HbA1c",
                "name": "Hemoglobin A1c",
                "result": "7.8",
                "unit": "%",
                "specimen": "Blood",
                "method": None,
                "panel_name": "Metabolic Panel",
                "reference_range": [{"low": "4.0", "high": "5.6", "text": "4.0 - 5.6 %"}],
            },
        ],
    }
)

CANNED_IMMUNIZATION_JSON = json.dumps(
    {
        "patient": {
            "name": "Amara Osei",
            "identifiers": {"mr": "1001"},
            "dob": "1990-03-15",
            "gender": "Female",
        },
        "service_provider": {
            "name": "MOH Kenya",
            "identifiers": None,
            "address": None,
            "contact": None,
        },
        "practitioner": None,
        "immunizations": [
            {
                "dosage_reason": "Single dose BCG",
                "dosage": "1",
                "vaccine_name": "BCG",
                "date": "1990-03-20",
                "patient_type": "PAEDIATRIC",
            },
            {
                "dosage_reason": "Yellow Fever single dose",
                "dosage": "1",
                "vaccine_name": "Yellow Fever",
                "date": "2015-08-10",
                "patient_type": "ADULT",
            },
        ],
    }
)


_CLI_ARGV_BY_COMMAND = {
        "chat": ["chat"],
        "ask": ["ask", "hello"],
        "extract": ["extract", "--document", "a.png"],
        "mdt": ["mdt", "a.pdf"],
    }


class ScriptedConversation:
    """Fake LiteRT-LM conversation that pops pre-scripted string replies."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.messages: list[Any] = []
        self.closed = False

    def send_message(self, message: Any) -> str:
        self.messages.append(message)
        if not self._replies:
            raise AssertionError("ScriptedConversation ran out of replies")
        return self._replies.pop(0)

    def close(self) -> None:
        self.closed = True


class ScriptedEngine:
    """Fake LiteRT-LM engine yielding one ``ScriptedConversation`` per ``create_conversation``."""

    def __init__(self, conversation_scripts: list[list[str]]) -> None:
        self._scripts = list(conversation_scripts)
        self.conversations: list[ScriptedConversation] = []

    def create_conversation(self, **kwargs: Any) -> ScriptedConversation:
        del kwargs
        if not self._scripts:
            raise AssertionError("ScriptedEngine ran out of conversation scripts")
        conv = ScriptedConversation(self._scripts.pop(0))
        self.conversations.append(conv)
        return conv

    def close(self) -> None:
        pass


@pytest.fixture(scope="module")
def mdt():
    """Load the Medical Data Toolkit via ``load_mdt(Settings.from_env())`` or skip cleanly."""
    try:
        return load_mdt(Settings.from_env())
    except MdtUnavailableError as exc:
        pytest.skip(str(exc))


# ---------------------------------------------------------------------------
# Unconditional tests (do not require medical-data-toolkit to be installed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "env_overrides", "expected_num", "expected_out", "expected_thinking"),
    [
        ("chat", {}, 4096, 2048, 512),
        ("ask", {}, 4096, 2048, 512),
        ("extract", {}, 4096, 2048, 0),
        ("mdt", {}, 8192, 4096, 0),
        ("chat", {"EDGE_THINKING_BUDGET": "0"}, 4096, 2048, 0),
        ("ask", {"EDGE_THINKING_BUDGET": "0"}, 4096, 2048, 0),
        ("extract", {"EDGE_THINKING_BUDGET": "128"}, 4096, 2048, 128),
        ("mdt", {"EDGE_THINKING_BUDGET": "256"}, 8192, 4096, 256),
        (
            "mdt",
            {"EDGE_MAX_NUM_TOKENS": "10240", "EDGE_MAX_OUTPUT_TOKENS": "3072"},
            10240,
            3072,
            0,
        ),
        ("chat", {"EDGE_MAX_NUM_TOKENS": "8192"}, 8192, 2048, 512),
    ],
)
def test_cli_applies_command_defaults_unless_overridden(
    monkeypatch,
    tmp_path,
    command,
    env_overrides,
    expected_num,
    expected_out,
    expected_thinking,
):
  monkeypatch.chdir(tmp_path)
  monkeypatch.delenv("EDGE_MAX_NUM_TOKENS", raising=False)
  monkeypatch.delenv("EDGE_MAX_OUTPUT_TOKENS", raising=False)
  monkeypatch.delenv("EDGE_THINKING_BUDGET", raising=False)
  for key, value in env_overrides.items():
    monkeypatch.setenv(key, value)
  captured: list[Settings] = []
  monkeypatch.setattr(
      cli_main, f"cmd_{command}", lambda s, _a: captured.append(s)
  )

  cli_main.main(_CLI_ARGV_BY_COMMAND[command])
  assert len(captured) == 1
  assert captured[0].max_num_tokens == expected_num
  assert captured[0].max_output_tokens == expected_out
  assert captured[0].thinking_budget == expected_thinking


def test_cli_respects_dotenv_thinking_budget_zero_override(
    monkeypatch, tmp_path
):
  (tmp_path / ".env").write_text("EDGE_THINKING_BUDGET=0\n", encoding="utf-8")
  monkeypatch.chdir(tmp_path)
  monkeypatch.delenv("EDGE_THINKING_BUDGET", raising=False)
  captured: list[Settings] = []
  monkeypatch.setattr(cli_main, "cmd_chat", lambda s, _a: captured.append(s))

  cli_main.main(["chat"])
  assert len(captured) == 1
  assert captured[0].thinking_budget == 0


def test_load_mdt_raises_helpful_install_message_when_missing(monkeypatch):
  real_import = builtins.__import__

  def block_mdt(name, *args, **kwargs):
    if name.startswith("src.document_to_fhir") or name.startswith(
        "google.fhir"
    ):
      raise ImportError(f"No module named {name!r}")
    return real_import(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", block_mdt)
  with pytest.raises(MdtUnavailableError) as exc_info:
    load_mdt(Settings(mdt_path=None))
  msg = str(exc_info.value)
  assert "./install.sh" in msg
  assert "--branch v2.0.0" in msg
  assert "requirements-core.txt" in msg
  assert "google-fhir-r4==0.11.0" in msg
  assert "EDGE_MDT_PATH" in msg


def test_build_mapper_registry_none_does_not_import_pandas(monkeypatch):
  real_import = builtins.__import__

  def forbid_pandas(name, *args, **kwargs):
    if name == "pandas" or name.startswith("pandas."):
      raise AssertionError("pandas must not be imported when yaml_path is None")
    return real_import(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", forbid_pandas)
  assert build_mapper_registry(None) is None
  assert build_mapper_registry("") is None


def test_process_document_rejects_unsupported_file_extension(tmp_path):
  bad_file = tmp_path / "notes.txt"
  bad_file.write_text("hello", encoding="utf-8")
  with pytest.raises(ValueError, match="expected a PNG/JPEG image or a PDF"):
    process_document(ScriptedEngine([]), Settings(), bad_file, mdt=None)


def test_render_pages_on_mixed_pdf_and_max_pages_enforcement():
  pytest.importorskip("pypdfium2", reason="PDF extra not installed")
  pytest.importorskip("PIL", reason="Pillow not installed")

  mixed_pdf = DOCS / "mixed_records_1001.pdf"
  assert mixed_pdf.is_file()

  pages = render_pages(mixed_pdf, dpi=150, max_pages=10)
  try:
    assert len(pages) == 3
    for idx, page in enumerate(pages, start=1):
      assert page.suffix == ".png"
      assert page.name.endswith(f"_p{idx}.png")
      assert page.stat().st_size > 5_000
  finally:
    shutil.rmtree(pages[0].parent, ignore_errors=True)

  with pytest.raises(ValueError, match="exceeding max_pages=2"):
    render_pages(mixed_pdf, dpi=150, max_pages=2)


def test_cli_mdt_dispatches_and_writes_canonical_json_and_bundles(
    monkeypatch, tmp_path, capsys
):
  fake_bundle = {"resourceType": "Bundle", "type": "document", "entry": []}
  fake_segment = types.SimpleNamespace(
      document_type=types.SimpleNamespace(value="LABORATORY_REPORT"),
      start_page=1,
      end_page=1,
      medical_document={"patient": {"name": "John Doe"}},
      fhir_bundle=fake_bundle,
  )

  class _FakeCompositeResult:
    standardized_medical_documents = [fake_segment]

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
      assert mode == "json"
      return {
          "standardized_medical_documents": [{
              "document_type": "LABORATORY_REPORT",
              "start_page": 1,
              "end_page": 1,
              "medical_document": {"patient": {"name": "John Doe"}},
              "fhir_bundle": fake_bundle,
          }],
          "metadata": None,
      }

  class _FakeDocType(enum.Enum):
    LABORATORY_REPORT = "LABORATORY_REPORT"
    PRESCRIPTION = "PRESCRIPTION"
    RADIOLOGY_REPORT = "RADIOLOGY_REPORT"
    IMMUNIZATION = "IMMUNIZATION"

  captured_settings: list[Settings] = []
  fake_mdt_ns = types.SimpleNamespace(
      schema_factory=types.SimpleNamespace(
          ABDM_DOCUMENT_TYPE_MAPPING={dt: object() for dt in _FakeDocType}
      )
  )
  monkeypatch.setattr(
      "medgemma_edge.mdt.load_mdt", lambda settings: fake_mdt_ns
  )

  def fake_make_engine(settings: Settings):
    captured_settings.append(settings)
    return ScriptedEngine([])

  monkeypatch.setattr("medgemma_edge.model.make_engine", fake_make_engine)
  monkeypatch.setattr(
      "medgemma_edge.mdt.process_document",
      lambda engine, settings, path, mdt=None: _FakeCompositeResult(),
  )

  monkeypatch.chdir(tmp_path)
  monkeypatch.delenv("EDGE_MAX_NUM_TOKENS", raising=False)
  monkeypatch.delenv("EDGE_MAX_OUTPUT_TOKENS", raising=False)
  monkeypatch.delenv("EDGE_THINKING_BUDGET", raising=False)
  out_dir = tmp_path / "out"
  cli_main.main([
      "mdt",
      str(DOCS / "sample_lab_report.pdf"),
      "--out",
      str(out_dir),
      "--json",
  ])
  assert len(captured_settings) == 1
  assert captured_settings[0].max_num_tokens >= 8192
  assert captured_settings[0].max_output_tokens == 4096
  assert captured_settings[0].thinking_budget == 0

  stdout = json.loads(capsys.readouterr().out)
  assert stdout["disclaimer"] == TOOL_DISCLAIMER
  assert "segments" not in stdout
  seg = stdout["standardized_medical_documents"][0]
  assert "status" not in seg
  assert "reason" not in seg
  assert seg["fhir_bundle"]["resourceType"] == "Bundle"
  assert (out_dir / "sample_lab_report_mdt_result.json").is_file()
  assert (
      out_dir / "sample_lab_report_segment_1_laboratory_report_bundle.json"
  ).is_file()


@pytest.mark.parametrize(
    ("segments", "expected_exit", "expected_err"),
    [
        ([], 1, "classification produced no document segments"),
        (
            [
                {
                    "document_type": "LABORATORY_REPORT",
                    "start_page": 1,
                    "end_page": 1,
                    "medical_document": None,
                    "fhir_bundle": None,
                }
            ],
            1,
            "1 segment(s) failed standardization",
        ),
        (
            [
                {
                    "document_type": "LABORATORY_REPORT",
                    "start_page": 1,
                    "end_page": 1,
                    "medical_document": None,
                    "fhir_bundle": None,
                    "error": "ValueError: JSON validation failed",
                }
            ],
            1,
            "ValueError: JSON validation failed",
        ),
        (
            [
                {
                    "document_type": "NON_MEDICAL",
                    "start_page": 1,
                    "end_page": 1,
                    "medical_document": None,
                    "fhir_bundle": None,
                }
            ],
            0,
            "",
        ),
    ],
)
def test_cli_mdt_exits_nonzero_on_empty_or_failed_segment(
    monkeypatch, capsys, segments, expected_exit, expected_err
):
    class _FakeResult:
        def model_dump(self, mode: str = "json") -> dict[str, Any]:
            assert mode == "json"
            return {"standardized_medical_documents": segments, "metadata": None}

    class _FakeDocType(enum.Enum):
        LABORATORY_REPORT = "LABORATORY_REPORT"
        PRESCRIPTION = "PRESCRIPTION"
        RADIOLOGY_REPORT = "RADIOLOGY_REPORT"
        IMMUNIZATION = "IMMUNIZATION"

    fake_mdt_ns = types.SimpleNamespace(
        schema_factory=types.SimpleNamespace(
            ABDM_DOCUMENT_TYPE_MAPPING={dt: object() for dt in _FakeDocType}
        )
    )
    monkeypatch.setattr("medgemma_edge.mdt.load_mdt", lambda settings: fake_mdt_ns)
    monkeypatch.setattr("medgemma_edge.model.make_engine", lambda settings: ScriptedEngine([]))
    monkeypatch.setattr(
        "medgemma_edge.mdt.process_document",
        lambda engine, settings, path, mdt=None: _FakeResult(),
    )

    if expected_exit:
        with pytest.raises(SystemExit) as exc_info:
            cli_main.main(["mdt", str(DOCS / "sample_lab_report.pdf"), "--json"])
        assert exc_info.value.code == expected_exit
    else:
        cli_main.main(["mdt", str(DOCS / "sample_lab_report.pdf"), "--json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["standardized_medical_documents"] == segments
    if expected_err:
        assert expected_err in captured.err


def test_cli_mdt_without_file_exits():
    with pytest.raises(SystemExit, match="specify a document path"):
        cli_main.main(["mdt"])


def test_litert_client_uses_caller_settings_max_output_tokens(monkeypatch):
    seen_settings: list[Settings] = []
    conv = ScriptedConversation(['{"ok": true}'])

    def fake_open_conversation(engine, settings, *, system_prompt):
        del engine, system_prompt
        seen_settings.append(settings)
        return conv

    fake_mdt = types.SimpleNamespace(
        llm_client=types.SimpleNamespace(
            MediaPart=bytes,
            MockResponse=lambda text, parsed: types.SimpleNamespace(
                text=text, parsed=parsed
            ),
        ),
        llm_util=types.SimpleNamespace(
            extract_json_from_llm_response=lambda text, raise_on_missing=False: text
        ),
    )
    monkeypatch.setattr(mdt_module, "open_conversation", fake_open_conversation)

    custom_settings = Settings(max_num_tokens=10240, max_output_tokens=3072)
    client = LiteRTLMClient(ScriptedEngine([]), custom_settings, fake_mdt)
    response = client.generate_content(["classify"])

    assert seen_settings == [custom_settings]
    assert seen_settings[0].max_num_tokens == 10240
    assert seen_settings[0].max_output_tokens == 3072
    assert response.text == '{"ok": true}'
    assert conv.closed


# ---------------------------------------------------------------------------
# MDT tests (run whenever medical-data-toolkit is reachable via EDGE_MDT_PATH or PYTHONPATH)
# ---------------------------------------------------------------------------


def test_load_mdt_recovers_from_namespace_src_and_registers_client(mdt, monkeypatch):
    fake_ns = types.ModuleType("src")
    monkeypatch.setitem(sys.modules, "src", fake_ns)
    reloaded = load_mdt(Settings.from_env())
    assert reloaded.abdm_medical_documents is not None
    client = LiteRTLMClient(ScriptedEngine([]), Settings(), reloaded)
    assert isinstance(client, reloaded.llm_client.LLMClient)
    assert client.supports_pdf is False


def test_compact_schema_size_and_field_coverage(mdt):
    lab_cls = mdt.abdm_medical_documents.AbdmLabReport
    skeleton_str = compact_schema(lab_cls)
    assert len(skeleton_str) < 2500
    skeleton = json.loads(skeleton_str)
    assert set(skeleton.keys()) == set(lab_cls.model_fields.keys())

    for doc_cfg in mdt.schema_factory.ABDM_DOCUMENT_TYPE_MAPPING.values():
        parsed = json.loads(compact_schema(doc_cfg.schema))
        assert "patient" in parsed

    comp_parsed = json.loads(compact_schema(mdt.composite_schema.CompositeDocument))
    assert "segments" in comp_parsed


def test_canned_lab_report_validates_and_generates_fhir_bundle(mdt):
    doc_cfg = mdt.schema_factory.get_abdm_document_config("LABORATORY_REPORT")
    doc = doc_cfg.schema.model_validate_json(CANNED_LAB_JSON)
    bundle_pb = doc_cfg.instantiate_fhir_generator().generate_fhir(doc)
    bundle = json.loads(mdt.json_format.print_fhir_to_json_string(bundle_pb))
    assert bundle["resourceType"] == "Bundle"
    assert bundle["type"] == "document"
    observations = [
        entry["resource"]
        for entry in bundle["entry"]
        if entry["resource"].get("resourceType") == "Observation"
        and "valueQuantity" in entry["resource"]
    ]
    assert len(observations) >= 2


def test_build_edge_standardizer_none_coding_does_not_import_pandas(mdt, monkeypatch):
    real_import = builtins.__import__

    def forbid_pandas(name, *args, **kwargs):
        if name == "pandas" or name.startswith("pandas."):
            raise AssertionError("pandas must not be imported without mdt_coding_config")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_pandas)
    standardizer = build_edge_standardizer(
        ScriptedEngine([]),
        Settings(mdt_coding_config=None),
        mdt=mdt,
    )
    assert standardizer.config.pdf_conversion_workers == 1
    assert standardizer.config.max_workers == 1
    assert standardizer.config.fail_on_segment_error is False
    assert standardizer.classifier.split_into_chunks is False
    assert callable(standardizer.classifier.prompt)


def test_process_document_processes_supported_and_passes_through_unsupported(mdt):
    classification_json = json.dumps(
        {
            "segments": [
                {
                    "reasoning": "Lab table on page 1",
                    "handwritten_content_percent": 0,
                    "document_type": "LABORATORY_REPORT",
                    "start_page": 1,
                    "end_page": 1,
                },
                {
                    "reasoning": "Immunization card on page 2",
                    "handwritten_content_percent": 0,
                    "document_type": "IMMUNIZATION",
                    "start_page": 2,
                    "end_page": 2,
                },
                {
                    "reasoning": "Referral slip on page 3",
                    "handwritten_content_percent": 0,
                    "document_type": "NON_MEDICAL",
                    "start_page": 3,
                    "end_page": 3,
                },
            ]
        }
    )
    engine = ScriptedEngine([[classification_json], [CANNED_LAB_JSON], [CANNED_IMMUNIZATION_JSON]])
    result = process_document(
        engine,
        Settings(),
        DOCS / "mixed_records_1001.pdf",
        mdt=mdt,
    )
    docs = result.standardized_medical_documents
    assert [d.document_type.value for d in docs] == [
        "LABORATORY_REPORT",
        "IMMUNIZATION",
        "NON_MEDICAL",
    ]
    assert docs[0].fhir_bundle is not None
    assert docs[0].fhir_bundle["resourceType"] == "Bundle"
    assert docs[1].fhir_bundle is not None
    assert docs[2].medical_document is None
    assert docs[2].fhir_bundle is None
    assert all(conv.closed for conv in engine.conversations)


def test_process_document_supports_png_and_enforces_max_pages(mdt):
    classification_json = json.dumps(
        {
            "segments": [
                {
                    "reasoning": "Immunization card",
                    "handwritten_content_percent": 0,
                    "document_type": "IMMUNIZATION",
                    "start_page": 1,
                    "end_page": 1,
                }
            ]
        }
    )
    engine = ScriptedEngine([[classification_json], [CANNED_IMMUNIZATION_JSON]])
    result = process_document(
        engine,
        Settings(),
        DOCS / "vaccination_card_1001.png",
        mdt=mdt,
    )
    assert len(result.standardized_medical_documents) == 1
    assert result.standardized_medical_documents[0].fhir_bundle is not None

    with pytest.raises(ValueError, match="exceeding max_pages=2"):
        process_document(
            ScriptedEngine([]),
            Settings(mdt_max_pages=2),
            DOCS / "mixed_records_1001.pdf",
            mdt=mdt,
        )


def test_repair_turn_strips_thoughts_and_recovers_in_two_sends(mdt):
    doc_cfg = mdt.schema_factory.get_abdm_document_config("LABORATORY_REPORT")
    engine = ScriptedEngine(
        [
            [
                "<thought>thinking</thought>{not valid json",
                f"<unused94>thought\nhidden<unused95>\n```json\n{CANNED_LAB_JSON}\n```",
            ]
        ]
    )
    client = LiteRTLMClient(engine, Settings(), mdt, max_repair_turns=1)
    extractor = doc_cfg.instantiate_extractor(client)
    image_bytes = (DOCS / "health_card_1001.png").read_bytes()
    doc = extractor.extract([image_bytes], mime_type="image/png")

    assert doc.patient.name == "John Doe"
    assert len(engine.conversations) == 1
    assert len(engine.conversations[0].messages) == 2
    assert "Your JSON failed validation" in str(engine.conversations[0].messages[1])
    assert engine.conversations[0].closed


def test_litert_client_zero_repair_turns_and_unknown_content_item(mdt):
    engine = ScriptedEngine([["{not valid json"]])
    client = LiteRTLMClient(engine, Settings(), mdt, max_repair_turns=0)
    doc_cfg = mdt.schema_factory.get_abdm_document_config("LABORATORY_REPORT")
    with pytest.raises(ValueError, match="JSON validation failed"):
        client.generate_content(["extract"], schema=doc_cfg.schema)
    assert len(engine.conversations) == 1
    assert len(engine.conversations[0].messages) == 1
    assert engine.conversations[0].closed

    # Validation errors must not leak raw extracted input_value fields (e.g., patient name).
    pii_payload = json.dumps({"patient": {"name": "SECRET_PATIENT_XYZ"}, "lab_tests": "not-a-list"})
    pii_client = LiteRTLMClient(
        ScriptedEngine([[pii_payload]]),
        Settings(),
        mdt,
        max_repair_turns=0,
    )
    with pytest.raises(ValueError, match="lab_tests") as exc_info:
        pii_client.generate_content(["extract"], schema=doc_cfg.schema)
    assert "SECRET_PATIENT_XYZ" not in str(exc_info.value)

    with pytest.raises(TypeError, match="Unsupported LiteRTLMClient content item type"):
        client.generate_content([object()])

    with pytest.raises(ValueError, match="max_repair_turns"):
        LiteRTLMClient(
            ScriptedEngine([]),
            Settings(),
            mdt,
            max_repair_turns=-1,
        )


def test_second_validation_failure_continues_without_raising(mdt):
    classification_json = json.dumps(
        {
            "segments": [
                {
                    "reasoning": "Lab page",
                    "handwritten_content_percent": 0,
                    "document_type": "LABORATORY_REPORT",
                    "start_page": 1,
                    "end_page": 1,
                }
            ]
        }
    )
    engine = ScriptedEngine([[classification_json], ["bad json 1", "bad json 2"]])
    result = process_document(
        engine,
        Settings(),
        DOCS / "health_card_1001.png",
        mdt=mdt,
    )
    assert len(result.standardized_medical_documents) == 1
    seg = result.standardized_medical_documents[0]
    assert seg.document_type.value == "LABORATORY_REPORT"
    assert seg.medical_document is None
    assert seg.fhir_bundle is None


def test_process_document_relabels_handwritten_medical_segment_as_passthrough(mdt):
    classification_json = json.dumps(
        {
            "segments": [
                {
                    "reasoning": "Mostly handwritten lab slip",
                    "handwritten_content_percent": 80,
                    "document_type": "LABORATORY_REPORT",
                    "start_page": 1,
                    "end_page": 1,
                }
            ]
        }
    )
    engine = ScriptedEngine([[classification_json]])
    result = process_document(
        engine,
        Settings(),
        DOCS / "health_card_1001.png",
        mdt=mdt,
    )
    assert len(result.standardized_medical_documents) == 1
    seg = result.standardized_medical_documents[0]
    assert seg.document_type.value == "HANDWRITTEN"
    assert seg.medical_document is None
    assert seg.fhir_bundle is None
    assert len(engine.conversations) == 1


def test_process_document_forwards_dpi_and_records_opt_in_timings(mdt):
    classification_json = json.dumps(
        {
            "segments": [
                {
                    "reasoning": "Lab page",
                    "handwritten_content_percent": 0,
                    "document_type": "LABORATORY_REPORT",
                    "start_page": 1,
                    "end_page": 1,
                }
            ]
        }
    )
    settings = Settings()
    default_standardizer = build_edge_standardizer(
        ScriptedEngine([]),
        settings,
        mdt=mdt,
    )
    assert default_standardizer.config.pdf_to_image_dpi == 300

    settings_dpi_standardizer = build_edge_standardizer(
        ScriptedEngine([]),
        Settings(mdt_dpi=200),
        mdt=mdt,
    )
    assert settings_dpi_standardizer.config.pdf_to_image_dpi == 200

    standardizer = build_edge_standardizer(
        ScriptedEngine([]),
        settings,
        mdt=mdt,
        dpi=250,
        record_timings=True,
    )
    assert standardizer.config.pdf_to_image_dpi == 250
    assert standardizer.return_metadata is True

    default_res = process_document(
        ScriptedEngine([[classification_json], [CANNED_LAB_JSON]]),
        settings,
        DOCS / "health_card_1001.png",
        mdt=mdt,
    )
    assert default_res.metadata is None

    timed_res = process_document(
        ScriptedEngine([[classification_json], [CANNED_LAB_JSON]]),
        settings,
        DOCS / "health_card_1001.png",
        mdt=mdt,
        record_timings=True,
    )
    assert timed_res.metadata is not None
    assert set(timed_res.metadata.latency_ms) >= {
        "total",
        "pre_processing",
        "classification",
        "standardization",
    }


def test_build_mapper_registry_codes_lab_tests_from_partial_laboratory_config(mdt, tmp_path):
    pytest.importorskip("pandas", reason="pandas / yaml not installed")
    analytes = tmp_path / "analytes.csv"
    analytes.write_text(
        "core_analyte,strict_synonyms,lenient_synonyms,LOINC_NUM,COMPONENT,TIME_ASPCT,SCALE_TYP,"
        "CLASSTYPE,COMMON_TEST_RANK,SYSTEM,PROPERTY,METHOD_TYP,LONG_COMMON_NAME,"
        "EXAMPLE_UCUM_UNITS\n"
        "Hemoglobin,\"['Hgb', 'Hb', 'Haemoglobin']\",[],718-7,Hemoglobin,Pt,Qn,1,4,Bld,MCnc,,"
        "Hemoglobin [Mass/volume] in Blood,g/dL\n",
        encoding="utf-8",
    )
    systems = tmp_path / "systems.csv"
    systems.write_text("canonical,synonym\nBld,Blood\n", encoding="utf-8")
    properties = tmp_path / "properties.csv"
    properties.write_text("property,synonym\nMCnc,g/dL\n", encoding="utf-8")
    config = tmp_path / "coding_config.yaml"
    config.write_text(
        f'loinc_analaytes_index_csv_path: "{analytes}"\n'
        f'loinc_system_kb_csv_path: "{systems}"\n'
        f'loinc_property_kb_csv_path: "{properties}"\n',
        encoding="utf-8",
    )

    # Needs EDGE_MDT_PATH / PYTHONPATH to resolve src.document_to_fhir inside build_mapper_registry
    registry = build_mapper_registry(config)
    assert registry is not None
    assert set(registry) == {mdt.resources.LabTest}

    classification_json = json.dumps(
        {
            "segments": [
                {
                    "reasoning": "Lab page",
                    "handwritten_content_percent": 0,
                    "document_type": "LABORATORY_REPORT",
                    "start_page": 1,
                    "end_page": 1,
                }
            ]
        }
    )
    lab_with_hg = json.dumps(
        {
            **json.loads(CANNED_LAB_JSON),
            "lab_tests": [
                {
                    "core_analyte": "Hemoglobin",
                    "name": "Haemoglobin",
                    "result": "7.6",
                    "unit": "g/dL",
                    "specimen": "Blood",
                    "method": None,
                    "panel_name": None,
                    "reference_range": None,
                }
            ],
        }
    )
    result = process_document(
        ScriptedEngine([[classification_json], [lab_with_hg]]),
        Settings(),
        DOCS / "health_card_1001.png",
        mdt=mdt,
        mapper_registry=registry,
    )
    bundle = result.standardized_medical_documents[0].fhir_bundle
    assert bundle is not None
    codings = [
        coding
        for entry in bundle["entry"]
        if entry["resource"].get("resourceType") == "Observation"
        for coding in entry["resource"].get("code", {}).get("coding", [])
    ]
    assert any(c.get("system") == "http://loinc.org" and c.get("code") == "718-7" for c in codings)


def test_strip_inline_thoughts_and_format_validation_errors():
    from medgemma_edge.mdt import _format_validation_errors, _strip_inline_thoughts

    assert _strip_inline_thoughts('<thought>plan</thought> {"a": 1}') == '{"a": 1}'
    assert _strip_inline_thoughts('<unused94>thought\nplan<unused95> {"a": 1}') == '{"a": 1}'
    assert _strip_inline_thoughts('<ctrl94>thought\nplan<ctrl95>{"a": 1}') == '{"a": 1}'
    assert _strip_inline_thoughts('prefix<unused95> {"a": 1}') == '{"a": 1}'

    class _FakeValidationError(ValueError):
        def errors(self):
            return [
                {"loc": ("patient", "name"), "msg": "Field required", "type": "missing"},
                {"loc": (), "msg": "bad root", "type": "value_error"},
                {"loc": ("a",), "msg": "err", "type": "t"},
            ]

    assert (
        _format_validation_errors(_FakeValidationError("boom"), max_errors=2)
        == "patient.name: Field required (missing); <root>: bad root (value_error); ... (+1 more)"
    )
    assert _format_validation_errors(ValueError("plain")) == "ValueError: plain"
