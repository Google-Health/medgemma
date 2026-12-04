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

"""Deterministic clinical calculators: BMI and eGFR (CKD-EPI 2021).

Arithmetic offloaded from the language model to Python functions. Each function is exposed to
the model as a tool; the type hints and the ``Args:`` section become the tool schema, so keep
them accurate and well-typed.
"""

import math
from typing import Any

from medgemma_edge.tools.common import TOOL_DISCLAIMER


def calculate_bmi(weight_kg: float, height_cm: float, age_years: int = -1) -> dict[str, Any]:
    """Calculate Body Mass Index (BMI) and its standard adult category.

    Args:
        weight_kg: Body weight in kilograms.
        height_cm: Height in centimetres.
        age_years: Age in whole years; pass it for a child when known. -1 means unknown (adult
            assumed). Under 18 the BMI is returned without an adult category.

    Returns:
        Dictionary with ``bmi``, ``category``, ``formula``, ``input``, and ``disclaimer`` (plus
        ``note`` under 18), or ``{"error": ...}`` if inputs are invalid.
    """
    try:
        weight_kg, height_cm = float(weight_kg), float(height_cm)
        age_years = int(float(age_years))
    except (TypeError, ValueError, OverflowError):
        return {"error": "weight_kg, height_cm and age_years must be numbers"}
    if not math.isfinite(weight_kg) or not math.isfinite(height_cm):
        return {"error": "weight_kg and height_cm must be positive"}
    if weight_kg <= 0 or height_cm <= 0:
        return {"error": "weight_kg and height_cm must be positive"}
    if age_years < -1:
        return {"error": "age_years must be 0 or more, or -1 if unknown"}

    bmi = round(weight_kg / (height_cm / 100) ** 2, 1)
    inputs: dict[str, Any] = {"weight_kg": weight_kg, "height_cm": height_cm}
    if age_years >= 0:
        inputs["age_years"] = age_years
    if 0 <= age_years < 18:
        # Adult BMI cut-offs do not apply to children, who are judged on BMI-for-age charts.
        return {
            "bmi": bmi,
            "category": None,
            "note": "Adult BMI categories do not apply under 18; use BMI-for-age growth charts.",
            "formula": "BMI = weight(kg) / height(m)^2",
            "input": inputs,
            "disclaimer": TOOL_DISCLAIMER,
        }
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal weight"
    elif bmi < 30:
        category = "Overweight"
    elif bmi < 35:
        category = "Obese class I"
    elif bmi < 40:
        category = "Obese class II"
    else:
        category = "Obese class III"
    return {
        "bmi": bmi,
        "category": category,
        "formula": "BMI = weight(kg) / height(m)^2 (adult categories)",
        "input": inputs,
        "disclaimer": TOOL_DISCLAIMER,
    }


def calculate_egfr(creatinine_mg_dl: float, age_years: int, sex: str) -> dict[str, Any]:
    """Estimate glomerular filtration rate (eGFR) with the race-free CKD-EPI 2021 equation.

    Args:
        creatinine_mg_dl: Serum creatinine in mg/dL.
        age_years: Age in years (adults, 18 and over).
        sex: "male" or "female".

    Returns:
        Dictionary with ``egfr``, ``unit``, ``ckd_stage``, ``stage_description``, ``equation``,
        ``input``, and ``disclaimer``, or ``{"error": ...}`` if inputs are invalid.
    """
    try:
        creatinine_mg_dl, age_years = float(creatinine_mg_dl), int(float(age_years))
    except (TypeError, ValueError, OverflowError):
        return {"error": "creatinine_mg_dl and age_years must be numbers"}
    if not math.isfinite(creatinine_mg_dl):
        return {"error": "creatinine_mg_dl and age_years must be positive"}
    if creatinine_mg_dl <= 0 or age_years <= 0:
        return {"error": "creatinine_mg_dl and age_years must be positive"}
    if age_years < 18:
        return {
            "error": "CKD-EPI 2021 is for adults (18 and over); children need a pediatric "
            "equation such as bedside Schwartz, which this tool does not include"
        }
    sex = str(sex).strip().lower()
    if sex not in ("male", "female"):
        return {"error": "sex must be 'male' or 'female'"}

    # Inker LA et al. New creatinine- and cystatin C-based equations to estimate GFR without
    # race. N Engl J Med 2021;385:1737-49.
    # CKD-EPI 2021: eGFR = 142 × min(Scr/κ,1)^α × max(Scr/κ,1)^-1.200 × 0.9938^age × 1.012 [female]
    kappa, alpha, sex_factor = (0.7, -0.241, 1.012) if sex == "female" else (0.9, -0.302, 1.0)
    ratio = creatinine_mg_dl / kappa
    egfr = 142 * min(ratio, 1.0) ** alpha * max(ratio, 1.0) ** -1.200 * 0.9938**age_years
    egfr = round(egfr * sex_factor, 1)

    # KDIGO 2012 GFR categories.
    if egfr >= 90:
        stage, description = "G1", "Normal or high"
    elif egfr >= 60:
        stage, description = "G2", "Mildly decreased"
    elif egfr >= 45:
        stage, description = "G3a", "Mildly to moderately decreased"
    elif egfr >= 30:
        stage, description = "G3b", "Moderately to severely decreased"
    elif egfr >= 15:
        stage, description = "G4", "Severely decreased"
    else:
        stage, description = "G5", "Kidney failure"
    return {
        "egfr": egfr,
        "unit": "mL/min/1.73m2",
        "ckd_stage": stage,
        "stage_description": description,
        "equation": "CKD-EPI 2021 (race-free)",
        "input": {"creatinine_mg_dl": creatinine_mg_dl, "age_years": age_years, "sex": sex},
        "disclaimer": TOOL_DISCLAIMER,
    }
