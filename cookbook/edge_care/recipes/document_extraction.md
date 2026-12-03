# Recipe: Document image or PDF → fixed JSON schema (on-device)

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

**Problem.** Turn a photographed or scanned document into structured data on
the device, with no server and no terminology lookups: a target JSON shape that
an app can store, display or sync later.

**How the reference does it.** `python -m medgemma_edge extract` opens a
separate conversation with no tools, sends the image with `DOCUMENT_PROMPT`
(which embeds the schema `DOCUMENT_SCHEMA` from
[`documents.py`](../src/medgemma_edge/documents.py) and instructs the model to
copy printed values as shown), and parses the reply with `parse_json_reply`. If
the reply is not valid JSON, the result is `"ok": false` with the raw model
text; the reference code does not retry or repair the reply. Output fields:
`document_type`, `issuer`, `patient`, `dates`, `entries`, `free_text_notes`.

- PNG and JPEG work with the base install. 150-DPI PNG renders of the four
  synthetic cards are committed in [`data/documents/`](../data/documents/).
- PDFs need the `[pdf]` extra (`pip install -e ".[pdf]"`): `pypdfium2` renders
  one page (page 1 by default, `--page N` for another) at 150 DPI.
- For multi-page splitting, Pydantic validation, terminology codes and HL7
  FHIR R4 output, use [`mdt_document_to_fhir.md`](mdt_document_to_fhir.md)
  instead.

**Needs.** Base install (`[pdf]` extra for PDFs). Runs offline.

## Examples

All inputs are synthetic documents with fictional people (see
[`data/README.md`](../data/README.md)).

### 1. Health card (`data/documents/health_card_1001.png`)

```bash
python -m medgemma_edge extract --document data/documents/health_card_1001.png
```

Illustrative sample output (unreviewed; captured with Gemma 4 E4B bundle, CPU, 72 s):

```json
{
  "ok": true,
  "document_type": "health card",
  "issuer": "MOH Kenya",
  "patient": {
    "name": "Amara Osei",
    "identifier": "1001",
    "dob": "1990-03-15",
    "sex": "Female"
  },
  "dates": [
    {"label": "LAST VISIT", "date": "2024-11-10"},
    {"label": "Next", "date": "2025-05-10"}
  ],
  "entries": [
    {"section": "DIAGNOSES", "label": "HIV-positive (B20)", "value": "on ART since 2019-06", "unit": null, "flag": null, "date": null},
    {"section": "DIAGNOSES", "label": "Hypertension (I10)", "value": "diagnosed 2020", "unit": null, "flag": null, "date": null},
    {"section": "DIAGNOSES", "label": "Malaria episode", "value": "2022-03", "unit": null, "flag": null, "date": null},
    {"section": "DIAGNOSES", "label": "treated", "value": "artemether-lumefantrine", "unit": null, "flag": null, "date": null},
    {"section": "MEDICATIONS", "label": "TDF/3TC/DTG 300/300/50mg", "value": "once daily (ART)", "unit": null, "flag": null, "date": null},
    {"section": "MEDICATIONS", "label": "Amlodipine 5mg", "value": "once daily (hypertension)", "unit": null, "flag": null, "date": null},
    {"section": "MEDICATIONS", "label": "Cotrimoxazole 960mg", "value": "once daily (prophylaxis)", "unit": null, "flag": null, "date": null},
    {"section": "ALLERGIES", "label": "Penicillin", "value": "rash", "unit": null, "flag": null, "date": null}
  ],
  "free_text_notes": null,
  "source_file": "data/documents/health_card_1001.png"
}
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

### 2. Referral slip (`data/documents/referral_slip_1001.png`)

```bash
python -m medgemma_edge extract --document data/documents/referral_slip_1001.png
```

Illustrative sample output (unreviewed; captured with Gemma 4 E4B bundle, CPU, 64 s):

```json
{
  "ok": true,
  "document_type": "referral slip",
  "issuer": "Kisumu District Hospital",
  "patient": {
    "name": "Amara Osei",
    "identifier": "1001",
    "dob": "1990-03-15",
    "sex": null
  },
  "dates": [
    {"label": "Date", "date": "2025-01-15"}
  ],
  "entries": [
    {"section": "REASON FOR REFERRAL:", "label": "Annual HIV viral load (last VL: undetectable, Nov 2023)", "value": null, "unit": null, "flag": null, "date": "Nov 2023"},
    {"section": "REASON FOR REFERRAL:", "label": "Blood pressure review - last reading 148/92 mmHg (Nov 2024)", "value": "148/92", "unit": "mmHg", "flag": null, "date": "Nov 2024"},
    {"section": "REASON FOR REFERRAL:", "label": "HPV vaccination catch-up", "value": null, "unit": null, "flag": null, "date": null},
    {"section": "REASON FOR REFERRAL:", "label": "TB post-treatment follow-up (12-month check due Jan 2025)", "value": null, "unit": null, "flag": null, "date": "Jan 2025"}
  ],
  "free_text_notes": "Patient stable on TDF/3TC/DTG. Adherence counselling completed. Referring Clinician: Dr. Otieno",
  "source_file": "data/documents/referral_slip_1001.png"
}
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

### 3. Immunization card (`data/documents/vaccination_card_1001.png`)

```bash
python -m medgemma_edge extract --document data/documents/vaccination_card_1001.png
```

Targets the same `DOCUMENT_SCHEMA` JSON structure with the immunization card
fields in `entries` (about 86 s on CPU in an illustrative run).

### 4. TB treatment card (`data/documents/tb_treatment_card_1001.png`)

```bash
python -m medgemma_edge extract --document data/documents/tb_treatment_card_1001.png
```

Targets the same `DOCUMENT_SCHEMA` JSON structure with the treatment-card
fields in `entries` (about 59 s on CPU in an illustrative run).

### 5. Multi-column lab report PDF (`data/documents/sample_lab_report.pdf`)

```bash
pip install -e ".[pdf]"
python -m medgemma_edge extract --document data/documents/sample_lab_report.pdf
```

Renders page 1 at 150 DPI and targets the same `DOCUMENT_SCHEMA` JSON structure
for the multi-column chemistry and metabolic panel table plus
`free_text_notes`.

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.
