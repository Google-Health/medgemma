# Tools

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
> See the [full disclaimer](../../../README.md#disclaimer).

The functions the on-device model can call. Each one is a plain, deterministic
Python function that runs offline in the same process. The system prompt asks
the model to supply the arguments and relay the returned fields, while the
Python function performs the calculation.
The rule tables and formulas are unvalidated examples that demonstrate tool
calling; they are not clinical guidance.

| Tool | Module | Returns | Based on |
|---|---|---|---|
| `calculate_bmi` | [`calculators.py`](calculators.py) | BMI and the adult category (no category under 18) | Standard adult BMI categories |
| `calculate_egfr` | [`calculators.py`](calculators.py) | eGFR and GFR category; an error under 18 | CKD-EPI 2021 (race-free), KDIGO 2012 categories |
| `check_general_wellbeing` | [`wellbeing.py`](wellbeing.py) | A fixed status (`NEEDS_ATTENTION` / `MODERATE_FOCUS` / `ON_TRACK`), flagged areas, and fixed guidance; an error under 18 | Illustrative adult non-clinical lifestyle rule table (stand-in example) |
| `search_guidelines` | [`guidelines.py`](guidelines.py) | Up to five passages with printed page numbers from the local index, or an empty list | The index built from [`data/guidelines/MANIFEST.json`](../../../data/guidelines/MANIFEST.json) |

Each module docstring names its sources and simplifications.
[`common.py`](common.py) holds the two disclaimer strings and `as_bool`. The
recipes [`calculators.md`](../../../recipes/calculators.md),
[`rule_table_tool_calling.md`](../../../recipes/rule_table_tool_calling.md) and
[`guideline_lookup.md`](../../../recipes/guideline_lookup.md) show the tools
in use.

## Adding a tool

1. Write a function with type hints and a Google-style docstring. LiteRT-LM
   builds the schema from them: the first docstring line becomes the tool
   description, each `Args:` entry becomes a parameter description, the hint
   sets the type (`float` → `number`, `int` → `integer`, `bool` → `boolean`,
   `str` → `string`), and parameters without a default are required.
2. Do **not** add `from __future__ import annotations` to a tool module: it
   turns the hints into strings and parameter types become `"string"`
   ([`tests/test_agent.py`](../../../tests/test_agent.py) catches this).
3. Expect loosely typed arguments from a small model (`"true"` for a boolean,
   `"3"` for an integer): coerce them (`as_bool`, `int(float(x))`).
4. Return a JSON-serializable `dict` that includes
   `"disclaimer": TOOL_DISCLAIMER`. Return `{"error": "..."}` instead of
   raising, so the model can report the problem or ask for the missing value.
5. Add the function to `TOOLS` in [`__init__.py`](__init__.py), tell the model
   when to call it in `SYSTEM_PROMPT` ([`agent.py`](../agent.py)), and add
   unit tests with known values.
