# Sample data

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

Small inputs for the recipes and tests. The sample files are synthetic or openly
licensed, and none contains protected health information (PHI). Sources,
citations and processing are in [`ATTRIBUTION.md`](ATTRIBUTION.md).

| File | What it is | Used by | License |
|---|---|---|---|
| `cxr_patient-001.jpg` | Chest X-ray, 512×512 JPEG (TCIA RIDER Pilot, through NCI IDC) | `recipes/multi_input_session.md` | CC BY 4.0 |
| `hplc_lab_report.jpg` | AI-generated image (Gemini) of a synthetic printed lab report, 1200×896 | `recipes/lab_report_photo.md`, `recipes/mdt_document_to_fhir.md` | — (synthetic) |
| `sample_audio_interview.wav` | 16 s English reading of a scripted consultation, 16 kHz mono 16-bit PCM (HumynLabs) | `recipes/medical_audio_transcription.md`, `recipes/multi_input_session.md`, `tests/integration_test_transcribe.py` | CC BY 4.0 |
| `documents/health_card_1001.pdf` (+ `.png`) | Synthetic health card | `recipes/document_extraction.md`, tests | — (synthetic) |
| `documents/referral_slip_1001.pdf` (+ `.png`) | Synthetic referral slip | `recipes/document_extraction.md`, `tests/test_documents.py` | — (synthetic) |
| `documents/vaccination_card_1001.pdf` (+ `.png`) | Synthetic immunization card | `recipes/document_extraction.md`, `recipes/mdt_document_to_fhir.md`, tests | — (synthetic) |
| `documents/tb_treatment_card_1001.pdf` (+ `.png`) | Synthetic TB treatment card | `recipes/document_extraction.md`, `tests/test_documents.py` | — (synthetic) |
| `documents/sample_lab_report.pdf` | Synthetic lab report that prints LOINC codes | `recipes/document_extraction.md`, `recipes/mdt_document_to_fhir.md`, tests | — (synthetic; LOINC notice in [`NOTICES`](../NOTICES)) |
| `documents/mixed_records_1001.pdf` | Three pages: the lab report, the immunization card and the referral slip | `recipes/mdt_document_to_fhir.md`, tests | — (synthetic) |
| `guidelines/MANIFEST.json` | Download URL, SHA-256 digest and index-build settings for the guideline PDF | `src/medgemma_edge/guideline_index.py`, `tools/guidelines.py`, `scripts/build_guideline_index.py` | — (written for this repository; the PDF's terms are in [`NOTICES`](../NOTICES)) |

- `documents/*.png` are 150-DPI renders of page 1 of the four card and slip
  PDFs, so `extract` works without a PDF library. PDF inputs need the `[pdf]`
  extra.
- Setup downloads the PDF named in `guidelines/MANIFEST.json` and builds its
  index in `EDGE_GUIDELINE_DIR` (default `~/.cache/medgemma_edge/guidelines/`).
  `search_guidelines` also reads `*.sqlite` indexes that you put in
  `data/guidelines/`; `.gitignore` keeps them out of version control. To open an
  index yourself, use `sqlite3.connect("file:...?mode=ro&immutable=1", uri=True)`;
  a plain read-only open creates `-wal` and `-shm` files next to it.
- Image inputs must be JPEG or PNG (the LiteRT-LM decoder does not read WebP).
  Audio for `transcribe` must be 16 kHz mono 16-bit PCM WAV.
