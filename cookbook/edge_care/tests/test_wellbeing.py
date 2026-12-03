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

"""General-wellbeing habit flags -> status mapping (illustrative rule table)."""

import pytest

from medgemma_edge.tools.wellbeing import (
    MODERATE_FOCUS,
    NEEDS_ATTENTION,
    ON_TRACK,
    check_general_wellbeing,
)


def test_no_gaps_is_on_track():
    result = check_general_wellbeing(age_years=35)
    assert result["status"] == ON_TRACK
    assert result["flagged_areas"] == []
    assert result["flagged_count"] == 0
    assert "source" in result
    assert "disclaimer" in result


@pytest.mark.parametrize(
    "factor",
    [
        "short_sleep",
        "low_water_intake",
        "low_fruit_veg_intake",
        "low_physical_activity",
        "high_daily_stress",
        "irregular_meals",
    ],
)
def test_single_gap_is_moderate_focus(factor):
    result = check_general_wellbeing(age_years=35, **{factor: True})
    assert result["status"] == MODERATE_FOCUS
    assert result["flagged_count"] == 1
    assert len(result["flagged_areas"]) == 1


def test_two_gaps_is_moderate_focus():
    result = check_general_wellbeing(age_years=42, short_sleep=True, low_water_intake=True)
    assert result["status"] == MODERATE_FOCUS
    assert result["flagged_count"] == 2
    assert result["flagged_areas"] == [
        "short sleep (under 7 hours)",
        "low water intake",
    ]


def test_three_or_more_gaps_is_needs_attention():
    result = check_general_wellbeing(
        age_years=38,
        short_sleep=True,
        low_water_intake=True,
        low_fruit_veg_intake=True,
    )
    assert result["status"] == NEEDS_ATTENTION
    assert result["flagged_count"] == 3
    assert result["flagged_areas"] == [
        "short sleep (under 7 hours)",
        "low water intake",
        "low fruit and vegetable intake",
    ]


def test_string_arguments_from_the_model_are_coerced():
    assert check_general_wellbeing(age_years="34", short_sleep="false")["status"] == ON_TRACK
    assert check_general_wellbeing(age_years="34.0", short_sleep="true")["status"] == MODERATE_FOCUS


@pytest.mark.parametrize("age", [-1, 0, 17, "thirty", "inf"])
def test_invalid_or_underage_returns_error(age):
    assert "error" in check_general_wellbeing(age_years=age)
