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

"""Reference test cases for BMI and CKD-EPI 2021 eGFR calculators, including children."""

import pytest

from medgemma_edge.tools.calculators import calculate_bmi, calculate_egfr


class TestBMI:
    def test_normal_weight(self):
        result = calculate_bmi(weight_kg=70.0, height_cm=175.0)
        assert result["bmi"] == pytest.approx(22.9, abs=0.05)
        assert result["category"] == "Normal weight"
        assert "disclaimer" in result

    def test_obese(self):
        result = calculate_bmi(weight_kg=100.0, height_cm=170.0)
        assert result["bmi"] == pytest.approx(34.6, abs=0.05)
        assert result["category"] == "Obese class I"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"weight_kg": 0, "height_cm": 175},
            {"weight_kg": "x", "height_cm": 175},
            {"weight_kg": float("nan"), "height_cm": 175},
            {"weight_kg": float("inf"), "height_cm": 175},
            {"weight_kg": 70, "height_cm": float("inf")},
            {"weight_kg": 70, "height_cm": float("nan")},
            {"weight_kg": "nan", "height_cm": 175},
        ],
    )
    def test_invalid_inputs(self, kwargs):
        assert "error" in calculate_bmi(**kwargs)

    def test_string_numbers_are_coerced(self):
        assert calculate_bmi("70", "175")["bmi"] == pytest.approx(22.9, abs=0.05)

    def test_child_gets_no_adult_category(self):
        result = calculate_bmi(weight_kg=7.8, height_cm=75.0, age_years=1)
        assert result["bmi"] == pytest.approx(13.9, abs=0.05)
        assert result["category"] is None
        assert "BMI-for-age" in result["note"]
        assert result["input"]["age_years"] == 1

    def test_infant_age_zero_is_a_child(self):
        assert calculate_bmi(weight_kg=6.0, height_cm=62.0, age_years=0)["category"] is None

    def test_adult_age_keeps_the_category(self):
        result = calculate_bmi(weight_kg=70.0, height_cm=175.0, age_years=18)
        assert result["category"] == "Normal weight"
        assert "note" not in result

    @pytest.mark.parametrize("age", [-2, "x", "inf", float("inf"), float("-inf"), float("nan")])
    def test_invalid_age(self, age):
        assert "error" in calculate_bmi(weight_kg=70.0, height_cm=175.0, age_years=age)


class TestEGFR:
    def test_normal_male(self):
        result = calculate_egfr(creatinine_mg_dl=0.9, age_years=40, sex="male")
        # CKD-EPI 2021: 142 * 1 * 1 * 0.9938^40 = 110.7
        assert result["egfr"] == pytest.approx(110.7, abs=0.1)
        assert result["ckd_stage"] == "G1"

    def test_ckd_stage_3b_male(self):
        result = calculate_egfr(creatinine_mg_dl=1.8, age_years=65, sex="male")
        # 142 * (2.0)^-1.2 * 0.9938^65 = 41.3
        assert result["egfr"] == pytest.approx(41.3, abs=0.1)
        assert result["ckd_stage"] == "G3b"

    def test_female_factor(self):
        result = calculate_egfr(creatinine_mg_dl=0.6, age_years=30, sex="Female")
        # 142 * (0.857)^-0.241 * 1 * 0.9938^30 * 1.012 = 123.8
        assert result["egfr"] == pytest.approx(123.8, abs=0.1)

    def test_invalid_sex(self):
        assert "error" in calculate_egfr(creatinine_mg_dl=1.0, age_years=40, sex="unknown")

    def test_invalid_numbers(self):
        assert "error" in calculate_egfr(creatinine_mg_dl=-1, age_years=40, sex="male")
        assert "error" in calculate_egfr(creatinine_mg_dl="abc", age_years=40, sex="male")
        assert "error" in calculate_egfr(creatinine_mg_dl=float("nan"), age_years=40, sex="male")
        assert "error" in calculate_egfr(creatinine_mg_dl=float("inf"), age_years=40, sex="male")
        assert "error" in calculate_egfr(creatinine_mg_dl=0.9, age_years="inf", sex="male")
        assert "error" in calculate_egfr(creatinine_mg_dl=0.9, age_years=float("nan"), sex="male")

    @pytest.mark.parametrize("age", [1, 17])
    def test_children_are_refused(self, age):
        result = calculate_egfr(creatinine_mg_dl=0.3, age_years=age, sex="male")
        assert "adults" in result["error"]
        assert "egfr" not in result

    def test_eighteen_is_an_adult(self):
        assert "egfr" in calculate_egfr(creatinine_mg_dl=0.9, age_years=18, sex="female")
