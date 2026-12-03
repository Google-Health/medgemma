# Recipe: Three input paths in one offline session (rule tool, image, transcript)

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

**Problem.** Serve three kinds of input with one on-device model and no
network: a typed question answered by a deterministic function, an image with
no function behind it, and text that came from speech recognition.

**How the reference does it.**

1. **Rule-table tool call.** `check_general_wellbeing` in
   [`tools/wellbeing.py`](../src/medgemma_edge/tools/wellbeing.py) applies an
   illustrative, non-clinical adult general-wellbeing lifestyle rule table to
   integer and boolean inputs. It returns `status` (`NEEDS_ATTENTION`,
   `MODERATE_FOCUS`, or `ON_TRACK`), `flagged_areas`, and predefined `guidance`
   text (and returns an error for ages under 18). The pattern is the same as in
   [`rule_table_tool_calling.md`](rule_table_tool_calling.md).
2. **Image input.** `ask --image` sends a chest X-ray JPEG
   (`data/cxr_patient-001.jpg`, TCIA RIDER Pilot, CC BY 4.0) to the model. No
   tool is involved and the output is not a reading or a result of step 1; the
   step shows the on-device image path.
3. **Transcript hand-off.** MedASR transcribes `data/sample_audio_interview.wav`,
   a person reviews the transcript, and only the reviewed text goes to the
   model. The full walkthrough is
   [`medical_audio_transcription.md`](medical_audio_transcription.md).

**Needs.** Base install. Step 3 also needs the `[medasr]` extra and Hugging
Face access to `google/medasr`.

## Example 1: rule-table tool call

This synthetic test input exercises mapping text onto
`check_general_wellbeing`'s integer and boolean arguments (replace this
stand-in function with your own validated logic). The intended pattern has the
model extract arguments from the prompt and call the local Python function,
while the return fields (`status`, `flagged_areas`, and `guidance`) are
computed deterministically by hard-coded rules in
[`tools/wellbeing.py`](../src/medgemma_edge/tools/wellbeing.py) rather than by
model reasoning:

```bash
python -m medgemma_edge ask "Synthetic test case for check_general_wellbeing: 42-year-old adult, sleeps 5 hours a night and reports high daily stress." --verbose
```

Sample tool call and deterministic Python return value (`--verbose`):

```
# 1. Sample tool call emitted by the model:
check_general_wellbeing(age_years=42, short_sleep=True, high_daily_stress=True)

# 2. Deterministic Python function (tools/wellbeing.py) evaluates hard-coded rules (no model reasoning):
-> {"status": "MODERATE_FOCUS",
    "flagged_areas": ["short sleep (under 7 hours)", "high daily stress"],
    "flagged_count": 2,
    "guidance": "One or two general-wellbeing areas were flagged. Focusing on steady daily habits in those areas can help support everyday wellbeing.",
    "source": "Illustrative adult general-wellbeing rule table (non-clinical example; replace with your own validated rules)", ...}
```

Because `status`, `flagged_areas`, and `guidance` are produced by the rule
table in `tools/wellbeing.py`, identical tool arguments yield consistent
structured return values from Python without LLM reasoning. After the tool
returns, the model is prompted to relay those returned fields and append
`ANSWER_DISCLAIMER`, though model argument extraction and wording can vary and
are unreviewed.

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

More synthetic inputs to try: three or more habit flags → `status:
"NEEDS_ATTENTION"` (see
[`rule_table_tool_calling.md`](rule_table_tool_calling.md)); no flags set →
`status: "ON_TRACK"`; `age_years < 18` → `{"error": ...}`.

## Example 2: image input (description only)

```bash
python -m medgemma_edge ask "Describe this chest X-ray." --image data/cxr_patient-001.jpg
```

Illustrative sample output (unreviewed; captured with Gemma 4 E4B bundle, CPU, 54 s; no tool call):

```markdown
This is a preliminary description of the chest X-ray:
*   The image shows a frontal view of the chest.
*   There is a large area of opacification (whiteness) in the lower left lung field, which appears to obscure the left hemidiaphragm and the left costophrenic angle.
*   The right lung field appears relatively clear, though the lower portion is partially obscured by the diaphragm/abdominal contents.
*   The cardiac silhouette appears within normal limits for size, though the left side is partially obscured by the opacification.
*   The bony structures of the ribs and clavicles are visible.

**DISCLAIMER: This output is generated by an AI research tool and has NOT been validated for clinical use. A qualified health professional must review it before any clinical decision.**
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

## Example 3: reviewed transcript as input

Step 1, transcribe with MedASR:

```bash
python -m medgemma_edge transcribe data/sample_audio_interview.wav
```

Read the transcript and edit any misheard words (MedASR is English only and
can mishear; [`medical_audio_transcription.md`](medical_audio_transcription.md)
shows a sample transcript and an illustrative correction).

Step 2, send the reviewed text:

```bash
python -m medgemma_edge ask "Confirmed dictation from a patient visit: \"Doctor, my third visit, and I'm hopeful but not fully better. Joint pain eased slightly, yet mornings are tough, and I'm exhausted. The last prescription helped a bit. Can you adjust it? I want to feel like myself again.\" List the symptoms the patient reports and what she asks for."
```

Illustrative sample output of step 2 (unreviewed; captured with Gemma 4 E4B bundle, CPU, 36 s; no tool call):

```markdown
The patient reports the following symptoms:
*   Joint pain (eased slightly)
*   Tough mornings
*   Exhaustion

The patient asks for:
*   An adjustment to her current prescription.

**DISCLAIMER: This output is generated by an AI research tool and has NOT been validated for clinical use. A qualified health professional must review it before any clinical decision.**
```

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

This text supplies no structured inputs for `check_general_wellbeing` or the
calculators, so no tool is called. Reviewed text is an ordinary prompt: when it
contains values a tool takes, the model calls the tool as in Example 1.
