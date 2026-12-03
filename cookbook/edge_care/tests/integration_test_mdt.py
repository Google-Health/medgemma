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

"""End-to-end Medical Data Toolkit (``mdt.py``) against the real model.

Skipped unless ``EDGE_RUN_MODEL=1`` and ``Google-Health/medical-data-toolkit`` is installed
(via ``EDGE_MDT_PATH`` or ``PYTHONPATH``).

    EDGE_RUN_MODEL=1 EDGE_MDT_PATH=~/medical-data-toolkit pytest tests/integration_test_mdt.py
"""

import dataclasses
import os
from pathlib import Path

import pytest

from medgemma_edge.config import Settings
from medgemma_edge.mdt import MdtUnavailableError, load_mdt, process_document
from medgemma_edge.model import make_engine

pytestmark = pytest.mark.skipif(
    os.environ.get("EDGE_RUN_MODEL") != "1", reason="set EDGE_RUN_MODEL=1 to run the model"
)

DOCS = Path(__file__).resolve().parents[1] / "data" / "documents"
BASE_SETTINGS = Settings.from_env()
SETTINGS = dataclasses.replace(
    BASE_SETTINGS,
    max_num_tokens=max(BASE_SETTINGS.max_num_tokens, 8192),
    max_output_tokens=max(BASE_SETTINGS.max_output_tokens, 4096),
)


@pytest.fixture(scope="module")
def mdt():
    """Load the Medical Data Toolkit via ``load_mdt(SETTINGS)`` or skip cleanly."""
    try:
        return load_mdt(SETTINGS)
    except MdtUnavailableError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def engine(mdt):
    """Load the LiteRT-LM engine once for this module with the MDT context window."""
    del mdt
    eng = make_engine(SETTINGS)
    yield eng
    eng.close()


def test_sample_lab_report_produces_fhir_observations(engine, mdt):
    result = process_document(engine, SETTINGS, DOCS / "sample_lab_report.pdf", mdt=mdt)
    docs = result.standardized_medical_documents
    assert len(docs) == 1
    seg = docs[0]
    assert seg.document_type.value == "LABORATORY_REPORT"
    assert seg.medical_document is not None
    assert seg.fhir_bundle is not None
    assert seg.fhir_bundle["resourceType"] == "Bundle"
    numeric_obs = [
        e["resource"]
        for e in seg.fhir_bundle["entry"]
        if e["resource"].get("resourceType") == "Observation" and "valueQuantity" in e["resource"]
    ]
    assert len(numeric_obs) >= 1


def test_vaccination_card_produces_fhir_immunizations(engine, mdt):
    result = process_document(engine, SETTINGS, DOCS / "vaccination_card_1001.png", mdt=mdt)
    docs = result.standardized_medical_documents
    assert len(docs) == 1
    seg = docs[0]
    assert seg.document_type.value == "IMMUNIZATION"
    assert seg.medical_document is not None
    assert seg.fhir_bundle is not None
    imm_entries = [
        e["resource"]
        for e in seg.fhir_bundle["entry"]
        if e["resource"].get("resourceType") == "Immunization"
    ]
    assert len(imm_entries) >= 1


def test_mixed_records_processes_lab_and_immunization_and_skips_referral(engine, mdt):
    result = process_document(engine, SETTINGS, DOCS / "mixed_records_1001.pdf", mdt=mdt)
    docs = result.standardized_medical_documents
    assert len(docs) == 3
    by_page = {doc.start_page: doc for doc in docs}
    assert by_page[1].document_type.value == "LABORATORY_REPORT"
    assert by_page[1].medical_document is not None
    assert by_page[1].fhir_bundle is not None
    assert by_page[2].document_type.value == "IMMUNIZATION"
    assert by_page[2].medical_document is not None
    assert by_page[2].fhir_bundle is not None
    assert by_page[3].fhir_bundle is None
