# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic general-wellbeing lifestyle rule table (non-clinical example).

The model is prompted to extract plain-text lifestyle habits into typed arguments and call this
function; the function evaluates hard-coded rules in Python and returns a deterministic status
label, the flagged areas, and predefined guidance text rather than leaving classification to the
model.

Scope: illustrative adult (18 and over) general-wellbeing example covering everyday habits
(sleep, hydration, fruit and vegetable intake, physical activity, daily stress, and meal
regularity). Replace this stand-in rule table with your own validated logic.
"""

import types
from typing import Any

from medgemma_edge.tools.common import TOOL_DISCLAIMER, as_bool

NEEDS_ATTENTION = "NEEDS_ATTENTION"
MODERATE_FOCUS = "MODERATE_FOCUS"
ON_TRACK = "ON_TRACK"

SOURCE = (
    "Illustrative adult general-wellbeing rule table "
    "(non-clinical example; replace with your own validated rules)"
)

GUIDANCE = types.MappingProxyType(
    {
        NEEDS_ATTENTION: (
            "Multiple general-wellbeing areas were flagged. Consider starting with one small, "
            "sustainable daily habit change and discussing overall wellness goals during a "
            "routine check-in."
        ),
        MODERATE_FOCUS: (
            "One or two general-wellbeing areas were flagged. Focusing on steady daily habits in "
            "those areas can help support everyday wellbeing."
        ),
        ON_TRACK: (
            "No general-wellbeing gaps were flagged from the reported habits. Keep maintaining "
            "balanced sleep, hydration, nutrition, and regular physical activity."
        ),
    }
)


def check_general_wellbeing(
    age_years: int,
    short_sleep: bool = False,
    low_water_intake: bool = False,
    low_fruit_veg_intake: bool = False,
    low_physical_activity: bool = False,
    high_daily_stress: bool = False,
    irregular_meals: bool = False,
) -> dict[str, Any]:
    """Classify adult general-wellbeing habits as NEEDS_ATTENTION, MODERATE_FOCUS or ON_TRACK.

    Pass True only for everyday lifestyle gaps explicitly reported in the input; leave unknown
    items False. Three or more flagged areas return NEEDS_ATTENTION, one or two return
    MODERATE_FOCUS, and zero return ON_TRACK.

    Args:
        age_years: Adult's age in whole years (18 and over).
        short_sleep: Regularly sleeping fewer than 7 hours per night.
        low_water_intake: Consistently drinking little water or feeling dehydrated.
        low_fruit_veg_intake: Eating few or no fruits and vegetables most days.
        low_physical_activity: Mostly sedentary with little weekly physical activity.
        high_daily_stress: Ongoing everyday stress or difficulty unwinding.
        irregular_meals: Frequently skipping meals or eating at irregular times.

    Returns:
        Dictionary with ``status``, ``flagged_areas``, ``flagged_count``, ``guidance``,
        ``source``, and ``disclaimer``, or ``{"error": ...}`` if ``age_years`` is invalid or
        under 18.
    """
    try:
        age_years = int(float(age_years))
    except (TypeError, ValueError, OverflowError):
        return {"error": "age_years must be a whole number"}
    if age_years < 18:
        return {
            "error": "check_general_wellbeing is for adults (18 and over); "
            "pass an adult age of 18 or older"
        }

    factors = {
        "short sleep (under 7 hours)": as_bool(short_sleep),
        "low water intake": as_bool(low_water_intake),
        "low fruit and vegetable intake": as_bool(low_fruit_veg_intake),
        "low physical activity": as_bool(low_physical_activity),
        "high daily stress": as_bool(high_daily_stress),
        "irregular meals": as_bool(irregular_meals),
    }
    flagged_areas = [name for name, present in factors.items() if present]
    flagged_count = len(flagged_areas)

    if flagged_count >= 3:
        status = NEEDS_ATTENTION
    elif flagged_count >= 1:
        status = MODERATE_FOCUS
    else:
        status = ON_TRACK

    return {
        "status": status,
        "flagged_areas": flagged_areas,
        "flagged_count": flagged_count,
        "guidance": GUIDANCE[status],
        "source": SOURCE,
        "disclaimer": TOOL_DISCLAIMER,
    }
