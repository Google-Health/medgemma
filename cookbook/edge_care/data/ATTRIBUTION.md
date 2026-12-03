# Data attribution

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

## What is in this directory

| File(s) | Origin | License |
|---|---|---|
| `cxr_patient-001.jpg` | Third-party ([TCIA RIDER Pilot](https://doi.org/10.7937/m87f-mz83), through NCI IDC), converted | CC BY 4.0 |
| `sample_audio_interview.wav` | Third-party ([HumynLabs](https://huggingface.co/datasets/HumynLabs/medical-prescription-english-audio)), converted | CC BY 4.0 |
| `hplc_lab_report.jpg` | Synthetic, AI-generated (Gemini) | — |
| `documents/*.pdf` (6 files), `documents/*.png` (4 files) | Synthetic, AI-generated (Gemini); print LOINC and ICD-10 codes | — (see [`NOTICES`](../NOTICES) entries 17 and 19) |
| `guidelines/MANIFEST.json` | Written for this repository: download URL, SHA-256 digest and index-build settings for the NHSRC handbook (see [`NOTICES`](../NOTICES) entry 16) | — |

## `cxr_patient-001.jpg`: chest X-ray (CC BY 4.0)

```
Lung Image Database Consortium (LIDC). (2023) RIDER Pilot [Data set].
The Cancer Imaging Archive (TCIA). https://doi.org/10.7937/m87f-mz83
Obtained through the NCI Imaging Data Commons (IDC), collection rider_pilot
(Fedorov A, et al. RadioGraphics 2023. https://doi.org/10.1148/rg.230180).
PatientID: 1.3.6.1.4.1.9328.50.2.0072, StudyInstanceUID: 1.3.6.1.4.1.9328.50.2.126361,
SeriesInstanceUID: 1.3.6.1.4.1.9328.50.2.126362 ("CHEST 2 VIEW", DX, instance 1 of 2),
SOPInstanceUID: 1.3.6.1.4.1.9328.50.2.126360.
IDC series UUID: 94e25f92-d7f8-44ad-91a5-24d697d89779, instance UUID:
8e2421c2-6e73-40a8-9e3a-f38a81735bb2. Source file:
https://storage.googleapis.com/idc-open-data/94e25f92-d7f8-44ad-91a5-24d697d89779/8e2421c2-6e73-40a8-9e3a-f38a81735bb2.dcm
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
https://creativecommons.org/licenses/by/4.0/
```

Use is also subject to the
[TCIA Data Usage Policy and Restrictions](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/),
which the collection page requires users to follow. If you redistribute this
file, keep the citation and pass the policy on.

Changes: the DICOM image was windowed with its VOI LUT, converted to 8-bit
`MONOCHROME2` grayscale and downsampled with Lanczos resampling to 512 px on
the longest edge. The committed file is a 512×512 baseline JPEG (28 KB; the
grayscale image is stored as 3 components).

## `sample_audio_interview.wav`: scripted consultation audio (CC BY 4.0)

```
HumynLabs (2025). "Medical Prescription English Audio Dataset."
Recording: "Audio, 7h28m pm - Sananda Ghosh.wav", a participant reading the
dataset's scripted text (joint pain, fatigue, medication follow-up).
Hugging Face: https://huggingface.co/datasets/HumynLabs/medical-prescription-english-audio
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
https://creativecommons.org/licenses/by/4.0/
```

Changes: converted from the dataset's 44.1 kHz stereo recording to 16 kHz
mono 16-bit PCM WAV (16.1 s, 514,262 bytes). Used as MedASR input.

Text as spoken in the recording (the script on the dataset card reads "Can we
adjust it?"): *"Doctor, my third visit, and I'm hopeful but not fully better.
Joint pain eased slightly, yet mornings are tough, and I'm exhausted. The last
prescription helped a bit. Can you adjust it? I want to feel like myself
again."*

## `hplc_lab_report.jpg` and `documents/*`: synthetic records

- `hplc_lab_report.jpg`: an AI-generated image (Gemini) of a hand-held,
  synthetic printed HPLC haemoglobin-variant report (fictional patient
  `Arjun Dhurve`, fictional hospital and values, generated people), 1200×896
  JPEG. Gemini's visible watermark is in the bottom-right corner.
- `documents/health_card_1001.pdf` (`.png`), `referral_slip_1001.pdf`
  (`.png`), `vaccination_card_1001.pdf` (`.png`), `tb_treatment_card_1001.pdf`
  (`.png`), `sample_lab_report.pdf`, and `mixed_records_1001.pdf` (3 pages:
  `sample_lab_report`, `vaccination_card_1001`, `referral_slip_1001`):
  synthetic documents with AI-generated (Gemini) content, laid out with the
  ReportLab library; `mixed_records_1001.pdf` joins three of them with pypdf.
  The four `.png` files are 150-DPI renders (1241×1754) of page 1 of the
  matching PDFs. The patients (`Amara Osei`, ID 1001, on the cards and slip;
  `John Smith` on the lab report), identifiers and values are fictional, and
  organization names printed on them do not indicate any affiliation or
  endorsement.
- `sample_lab_report.pdf` prints the LOINC codes of its 11 tests (LOINC notice
  in [`NOTICES`](../NOTICES) entry 17). `health_card_1001` prints the ICD-10
  codes B20, I10 and B54 ([`NOTICES`](../NOTICES) entry 19).
