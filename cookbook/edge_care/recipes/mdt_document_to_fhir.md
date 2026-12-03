# Recipe: On-device document → FHIR R4 Bundle (Medical Data Toolkit)

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->
<!-- disableFinding(LINE_OVER_80) -->

> [!CAUTION]
> **Educational starting points, not a complete or verified solution.** This
> codebase shows software techniques for narrow technical problems. The code is
> not production-grade nor validated for clinical use. To use the code, you need
> to set up your runtime environment, adapt it to your programming language (it
> is written in Python), and run it against your own instance of HAI-DEF models
> that you have separately fine-tuned, localized, and evaluated according to
> your requirements. The code in this repository is licensed under Apache 2.0,
> while use of MedGemma or other HAI-DEF model weights remains governed by the
> [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
> and
> [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).
> See the [full disclaimer](../README.md#disclaimer).

**Problem.** Convert a document (an image or a multi-page PDF) into
schema-checked structured records and HL7 FHIR R4 Bundles on the device, by
reusing an existing open-source pipeline with an on-device model instead of
writing a new pipeline.

**Needs.** The Medical Data Toolkit checkout and its Python packages
(`./install.sh`; Python 3.11+). Runs offline.

## Overview

The `mdt` command runs the 4-stage [Google Health Medical Data Toolkit](https://github.com/Google-Health/medical-data-toolkit)
(`document_to_fhir`) pipeline locally on the device using the LiteRT-LM engine
(MedGemma 2 E4B, `medgemma-2-e4b-it.litertlm`):

1. **Page rendering (`pdf_util.convert_pdf_pages_to_png_images`):** renders single- or multi-page
   PDFs at 300 DPI by default (configurable via `EDGE_MDT_DPI`, capped by `EDGE_MDT_MAX_PAGES=10`)
   or reads a PNG/JPEG directly.
2. **Classification & segmentation (`MultiDocumentClassifier`):** classifies contiguous page
   ranges into `CompositeDocument` segments in a single fresh conversation (`split_into_chunks=False`),
   then runs `process_handwritten_medical_pages()` (>33% `handwritten_content_percent` re-labels
   medical segments as `HANDWRITTEN` so handwritten records are passed through unextracted,
   matching MDT's printed-document-only scope).
3. **Structured extraction (`AbdmDocumentConfig.instantiate_extractor`):** extracts schema-checked ABDM
   Pydantic documents for the four supported types (`LABORATORY_REPORT`, `PRESCRIPTION`,
   `RADIOLOGY_REPORT`, `IMMUNIZATION`) using a compact schema skeleton (`< 2.5 KB`,
   `EDGE_MAX_NUM_TOKENS=8192`, `EDGE_MAX_OUTPUT_TOKENS=4096`) and up to one
   validation-repair turn per segment. Other types (`NON_MEDICAL`, `HEALTH_DOCUMENT_RECORD`,
   `HANDWRITTEN`, `SMART_REPORT`, `RADIOLOGY_IMAGE`, `DISCHARGE_SUMMARY`, etc.) pass through in
   `standardized_medical_documents` with `"medical_document": null` and `"fhir_bundle": null`.
4. **Terminology enrichment & FHIR R4 serialization (`MedicalDocumentStandardizer`):**
   maps LOINC/SNOMED-CT codes via `mapper_factory(..., allow_partial=True)` when
   `EDGE_MDT_CODING_CONFIG` points to a YAML file with built knowledge bases, then generates an
   HL7 FHIR R4 Document `Bundle` JSON via the four `Abdm*FhirGenerator` classes and returns
   a `StandardizedCompositeMedicalDocumentWithContext` (`__main__.py` appends `"disclaimer"`).

> **Which command (`extract` vs `mdt`):** use `extract` ([`document_extraction.md`](document_extraction.md))
> for flat app JSON across any document image (health cards, referral slips, TB treatment
> cards, lab photos) with zero extra dependencies on PNG/JPEG; use `mdt` when you need multi-page
> segmentation, ABDM Pydantic validation, and HL7 FHIR R4 `Bundle` output.

## Setup

```bash
# Recommended one-step setup (clones MDT, installs requirements-core.txt + google-fhir-r4,
# and builds coding KBs when LOINC_CSV / LOINC_ZIP / RSNA_PLAYBOOK_CSV / SNOMED_* point at your
# licensed files; see ./install.sh --help and NOTICES):
./install.sh
export EDGE_MDT_PATH=~/medical-data-toolkit

# Or manually (requires Python 3.11+):
git clone --depth 1 --branch v2.0.0 https://github.com/Google-Health/medical-data-toolkit.git ~/medical-data-toolkit
pip install --ignore-requires-python --no-deps "google-fhir-core==0.11.0" "google-fhir-r4==0.11.0"
pip install -r ~/medical-data-toolkit/requirements-core.txt
export EDGE_MDT_PATH=~/medical-data-toolkit
```

## Illustrative examples (unreviewed sample runs captured offline on CPU before MedGemma 2 E4B became the default model)

### 1. HPLC haemoglobin-variant lab report photo (`data/hplc_lab_report.jpg`)

```bash
python -m medgemma_edge mdt data/hplc_lab_report.jpg --out outputs/
```

#### Illustrative sample output (CPU, 102.9 s)

In this sample run, the pipeline classifies page 1..1 as `LABORATORY_REPORT`,
extracts an `AbdmLabReport`, and generates a FHIR R4 Document `Bundle`
(`Composition`, `Patient`, `Practitioner`, `Organization`, `Encounter`, test
`Observation`s, a panel `Observation`, and a `DiagnosticReport`):

```json
{
  "standardized_medical_documents": [
    {
      "document_type": "LABORATORY_REPORT",
      "start_page": 1,
      "end_page": 1,
      "medical_document": {
        "sample_collection_time": "2026-05-12T00:00:00.000Z",
        "patient": {
          "name": "Arjun Dhurve",
          "identifiers": {"mr": null},
          "dob": null,
          "gender": "M"
        },
        "service_provider": {
          "name": "GOVERNMENT DISTRICT HOSPITAL, SATPURA (M.P.)",
          "identifiers": {"prn": null},
          "address": {"street": null, "city": "SATPURA", "state": "M.P.", "postal_code": null, "country": null},
          "contact": {"phone": null, "email": null, "fax": null, "website": null}
        },
        "practitioner": {
          "name": "Dr. M. Rathore",
          "identifiers": {"md": null},
          "qualification": "MD (Pathology)"
        },
        "lab_tests": [
          {
            "core_analyte": "Hemoglobin",
            "name": "Haemoglobin",
            "result": "7.6",
            "unit": "g/dL",
            "specimen": null,
            "method": null,
            "panel_name": "HAEMOGLOBIN VARIANT ANALYSIS (HPLC)",
            "panel_loinc_code": null,
            "reference_range": [{"low": "10.5", "high": "13.5", "text": null}],
            "loinc_code": null,
            "loinc_common_name": null
          },
          {
            "core_analyte": "Hemoglobin F",
            "name": "Hb F",
            "result": "21.4",
            "unit": "%",
            "specimen": null,
            "method": null,
            "panel_name": "HAEMOGLOBIN VARIANT ANALYSIS (HPLC)",
            "panel_loinc_code": null,
            "reference_range": [{"low": null, "high": "2.0", "text": null}],
            "loinc_code": null,
            "loinc_common_name": null
          },
          {
            "core_analyte": "Hemoglobin A2",
            "name": "Hb A2",
            "result": "3.1",
            "unit": "%",
            "specimen": null,
            "method": null,
            "panel_name": "HAEMOGLOBIN VARIANT ANALYSIS (HPLC)",
            "panel_loinc_code": null,
            "reference_range": [{"low": "2.0", "high": "3.5", "text": null}],
            "loinc_code": null,
            "loinc_common_name": null
          },
          {
            "core_analyte": "Hemoglobin S",
            "name": "Hb S",
            "result": "75.5",
            "unit": "%",
            "specimen": null,
            "method": null,
            "panel_name": "HAEMOGLOBIN VARIANT ANALYSIS (HPLC)",
            "panel_loinc_code": null,
            "reference_range": [{"low": null, "high": null, "text": "Absent"}],
            "loinc_code": null,
            "loinc_common_name": null
          },
          {
            "core_analyte": "Sickle solubility",
            "name": "Sickle solubility test",
            "result": "POSITIVE",
            "unit": null,
            "specimen": null,
            "method": null,
            "panel_name": "HAEMOGLOBIN VARIANT ANALYSIS (HPLC)",
            "panel_loinc_code": null,
            "reference_range": [{"low": null, "high": null, "text": "Negative"}],
            "loinc_code": null,
            "loinc_common_name": null
          }
        ]
      },
      "fhir_bundle": {
        "resourceType": "Bundle",
        "type": "document",
        "entry": [
          {"resource": {"resourceType": "Composition", "status": "final", "title": "Diagnostic Report Record"}},
          {"resource": {"resourceType": "Patient", "name": [{"text": "Arjun Dhurve", "family": "Dhurve", "given": ["Arjun"]}], "gender": "male"}},
          {"resource": {"resourceType": "Practitioner", "name": [{"text": "Dr. M. Rathore", "family": "Rathore", "given": ["M."], "prefix": ["Dr."]}]}},
          {"resource": {"resourceType": "Organization", "name": "GOVERNMENT DISTRICT HOSPITAL, SATPURA (M.P.)"}},
          {"resource": {"resourceType": "Encounter", "status": "finished"}},
          {"resource": {"resourceType": "Observation", "status": "final", "code": {"text": "Haemoglobin"}, "valueQuantity": {"value": 7.6, "unit": "g/dL", "system": "http://unitsofmeasure.org", "code": "g/dL"}}},
          {"resource": {"resourceType": "Observation", "status": "final", "code": {"text": "Hb F"}, "valueQuantity": {"value": 21.4, "unit": "%", "system": "http://unitsofmeasure.org", "code": "%"}}},
          {"resource": {"resourceType": "Observation", "status": "final", "code": {"text": "Hb A2"}, "valueQuantity": {"value": 3.1, "unit": "%", "system": "http://unitsofmeasure.org", "code": "%"}}},
          {"resource": {"resourceType": "Observation", "status": "final", "code": {"text": "Hb S"}, "valueQuantity": {"value": 75.5, "unit": "%", "system": "http://unitsofmeasure.org", "code": "%"}}},
          {"resource": {"resourceType": "Observation", "status": "final", "code": {"text": "Sickle solubility test"}, "valueString": "POSITIVE"}},
          {"resource": {"resourceType": "Observation", "status": "final", "code": {"text": "HAEMOGLOBIN VARIANT ANALYSIS (HPLC)"}}},
          {"resource": {"resourceType": "DiagnosticReport", "status": "final", "code": {"text": "Laboratory Report"}}}
        ]
      }
    }
  ],
  "metadata": null,
  "disclaimer": "Research use only; not validated for clinical decisions."
}
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

### 2. Multi-column clinical chemistry lab report PDF (`data/documents/sample_lab_report.pdf`)

```bash
python -m medgemma_edge mdt data/documents/sample_lab_report.pdf --out outputs/
```

#### Illustrative sample output summary (CPU, 169.1 s)

In this sample run, the pipeline classifies page 1..1 as `LABORATORY_REPORT`,
extracts an `AbdmLabReport` (patient, practitioner, organization, and
`lab_tests` entries), and produces an 18-entry FHIR R4 `Bundle` (`Observation`
resources with `valueQuantity`, a panel `Observation`, `DiagnosticReport`,
`Composition`, `Patient`, `Practitioner`, `Organization`, and `Encounter`).

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

### 3. Immunization card (`data/documents/vaccination_card_1001.png`)

```bash
python -m medgemma_edge mdt data/documents/vaccination_card_1001.png --out outputs/
```

#### Illustrative sample output (CPU, 66.1 s)

In this sample run, the pipeline classifies page 1..1 as `IMMUNIZATION`,
extracts an `AbdmImmunizationRecord`, and generates an 8-entry FHIR R4 `Bundle`
(`Composition`, `Patient`, `Encounter`, and `Immunization` resources):

```json
{
  "document_type": "IMMUNIZATION",
  "start_page": 1,
  "end_page": 1,
  "medical_document": {
    "patient": {"name": "Amara Osei", "identifiers": {"mr": "1001"}, "dob": null, "gender": null},
    "service_provider": null,
    "practitioner": null,
    "immunizations": [
      {"dosage_reason": "N/A", "dosage": "N/A", "vaccine_name": "BCG", "date": "2019-03-15", "patient_type": "UNKNOWN", "vaccine_code": null, "vaccine_code_name": null},
      {"dosage_reason": "N/A", "dosage": "N/A", "vaccine_name": "OPV 0,1,2,3", "date": "2019-03-03", "patient_type": "UNKNOWN", "vaccine_code": null, "vaccine_code_name": null},
      {"dosage_reason": "N/A", "dosage": "N/A", "vaccine_name": "DPT-HepB-Hib 1,2,3", "date": "2019-04-04", "patient_type": "UNKNOWN", "vaccine_code": null, "vaccine_code_name": null},
      {"dosage_reason": "N/A", "dosage": "N/A", "vaccine_name": "Measles-Rubella", "date": "2020-12-15", "patient_type": "UNKNOWN", "vaccine_code": null, "vaccine_code_name": null},
      {"dosage_reason": "N/A", "dosage": "N/A", "vaccine_name": "Yellow Fever", "date": "2021-01-10", "patient_type": "UNKNOWN", "vaccine_code": null, "vaccine_code_name": null}
    ]
  }
}
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

### 4. Multi-page composite PDF (`data/documents/mixed_records_1001.pdf`)

`mixed_records_1001.pdf` combines three different pages in one PDF:
- Page 1: laboratory report (`sample_lab_report.pdf`)
- Page 2: immunization card (`vaccination_card_1001.pdf`)
- Page 3: clinic referral slip (`referral_slip_1001.pdf`)

```bash
python -m medgemma_edge mdt data/documents/mixed_records_1001.pdf --out outputs/
```

#### Illustrative sample output summary (CPU, 227.5 s)

In this sample run, `mdt` renders all 3 pages at 150 DPI, segments them in a
single classification call, processes the two supported ABDM segments into
separate FHIR R4 Document `Bundle`s, and passes page 3 through unextracted:

```json
{
  "standardized_medical_documents": [
    {
      "document_type": "LABORATORY_REPORT",
      "start_page": 1,
      "end_page": 1,
      "medical_document": {"...": "AbdmLabReport (11 lab_tests)"},
      "fhir_bundle": {"resourceType": "Bundle", "type": "document", "entry": ["... 18 entries ..."]}
    },
    {
      "document_type": "IMMUNIZATION",
      "start_page": 2,
      "end_page": 2,
      "medical_document": {"...": "AbdmImmunizationRecord (5 immunizations)"},
      "fhir_bundle": {"resourceType": "Bundle", "type": "document", "entry": ["... 8 entries ..."]}
    },
    {
      "document_type": "HEALTH_DOCUMENT_RECORD",
      "start_page": 3,
      "end_page": 3,
      "medical_document": null,
      "fhir_bundle": null
    }
  ],
  "metadata": null,
  "disclaimer": "Research use only; not validated for clinical decisions."
}
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.
