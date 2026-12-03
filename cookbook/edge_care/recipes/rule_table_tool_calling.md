# Recipe: Rule-table tool calling (boolean inputs, fixed outputs)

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

**Problem.** A small on-device model should not classify an input against a
rule table by itself. Instead, prompt the model to map free text onto the
boolean parameters of a deterministic function, call it, and relay the
function's returned fields.

**How the reference does it.** `check_general_wellbeing` in
[`tools/wellbeing.py`](../src/medgemma_edge/tools/wellbeing.py) is a plain
Python function; LiteRT-LM turns its type hints and docstring into the tool
schema. The rule table inside it is an illustrative, non-clinical adult
general-wellbeing lifestyle checklist covering daily habits (sleep,
hydration, fruit and vegetable intake, physical activity, daily stress, and
meal regularity); treat it as a stand-in for any deterministic rule table and
replace it with your own validated logic. It returns one of three predefined
status labels (`NEEDS_ATTENTION`, `MODERATE_FOCUS`, `ON_TRACK`), the flagged
areas, and predefined guidance text. The system prompt
([`agent.py`](../src/medgemma_edge/agent.py)) instructs the model to call the
tool first and to report only status labels returned by the tool.

**Needs.** Base install. Runs offline.

## Example

This synthetic test input exercises mapping text onto `check_general_wellbeing`'s
integer and boolean arguments (replace this stand-in function and its rules
with your own validated logic). The intended pattern has the model extract
structured arguments from the prompt and call the local Python function, while
the status label and guidance text are computed deterministically by hard-coded
rules in [`tools/wellbeing.py`](../src/medgemma_edge/tools/wellbeing.py) rather
than by model reasoning:

```bash
python -m medgemma_edge ask "Synthetic test case for check_general_wellbeing: 38-year-old adult, sleeps 5 hours a night, rarely drinks water, eats few fruits or vegetables." --verbose
```

Sample tool call and deterministic Python return value (`--verbose`):

```
# 1. Sample tool call emitted by the model:
check_general_wellbeing(age_years=38, short_sleep=True, low_water_intake=True, low_fruit_veg_intake=True)

# 2. Deterministic Python function (tools/wellbeing.py) evaluates hard-coded rules (no model reasoning):
-> {"status": "NEEDS_ATTENTION",
    "flagged_areas": ["short sleep (under 7 hours)", "low water intake", "low fruit and vegetable intake"],
    "flagged_count": 3,
    "guidance": "Multiple general-wellbeing areas were flagged. Consider starting with one small, sustainable daily habit change and discussing overall wellness goals during a routine check-in.",
    "source": "Illustrative adult general-wellbeing rule table (non-clinical example; replace with your own validated rules)", ...}
```

Because `status`, `flagged_areas`, and `guidance` are computed directly by the
rule table in `tools/wellbeing.py`, identical tool arguments yield consistent
structured return values from Python. After the tool returns, the model is
prompted to relay the returned `status` (here `NEEDS_ATTENTION`) and guidance
text and append `ANSWER_DISCLAIMER`, though model argument extraction and
wording can vary and are unreviewed. Inspect `--verbose` output (or
`Turn.tool_calls` in code) to check the arguments passed to the tool.

> [!NOTE]
> Response is shown to showcase output formatting. Accuracy of responses has not
> been validated. Users are expected to independently tune and validate HAI-DEF
> models for their use cases.

## More synthetic inputs to try

- A single habit gap (for example, `short_sleep=True` only) → returns
  `MODERATE_FOCUS`.
- An all-false input that sets none of the boolean habit flags → returns the
  default bucket (`ON_TRACK`).
- An age under 18 (`age_years=16`) → the tool returns `{"error": ...}` because
  this illustrative rule table is scoped to adults (18 and over).
- An underspecified input with missing required fields (such as age): the
  system prompt tells the model to ask for the missing values rather than
  guess.
