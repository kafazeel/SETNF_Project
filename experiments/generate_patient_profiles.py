"""
generate_patient_profiles.py
============================
Generates 50 patient profiles (5 question templates × 10 condition types)
and saves them to patient_profiles_50.json.

Run this ONCE before evaluate_50.py:
    python generate_patient_profiles.py [--seed 42] [--output patient_profiles_50.json]
"""

import argparse
import json
import random
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Condition configurations
# ──────────────────────────────────────────────────────────────────────────────
CONDITION_CONFIGS = [
    {
        "label":        "T2D_Simple",
        "conditions":   "Type 2 Diabetes",
        "goals":        "Glycemic control, weight management",
        "difficulty":   "medium",
        "xai_keywords": ["glycemic", "HbA1c", "insulin", "fiber", "GI"],
    },
    {
        "label":        "T2D_HTN",
        "conditions":   "Type 2 Diabetes, Hypertension",
        "goals":        "Glycemic control, BP reduction",
        "difficulty":   "medium",
        "xai_keywords": ["glycemic", "HbA1c", "sodium", "fiber", "potassium"],
    },
    {
        "label":        "MetSyn_Full",
        "conditions":   "Full Metabolic Syndrome — Obesity, Type 2 Diabetes, Hypertension, Dyslipidemia",
        "goals":        "Comprehensive metabolic management, weight loss",
        "difficulty":   "hard",
        "xai_keywords": ["metabolic", "glycemic", "sodium", "fiber", "calorie deficit"],
    },
    {
        "label":        "PCOS_PreDiabetes",
        "conditions":   "PCOS, Pre-diabetes, Obesity",
        "goals":        "Insulin sensitivity, hormonal balance, weight loss",
        "difficulty":   "hard",
        "xai_keywords": ["insulin", "PCOS", "protein", "GI", "fiber"],
    },
    {
        "label":        "HTN_Hyperuricemia",
        "conditions":   "Hypertension, Hyperuricemia, Gout risk",
        "goals":        "BP control, uric acid reduction",
        "difficulty":   "medium",
        "xai_keywords": ["sodium", "purine", "uric acid", "potassium", "hydration"],
    },
    {
        "label":        "T2D_HighCholesterol",
        "conditions":   "Type 2 Diabetes, High LDL Cholesterol",
        "goals":        "Glycemic control, LDL reduction",
        "difficulty":   "medium",
        "xai_keywords": ["LDL", "cholesterol", "fiber", "glycemic", "saturated fat"],
    },
    {
        "label":        "CKD_T2D",
        "conditions":   "Chronic Kidney Disease Stage 3, Type 2 Diabetes",
        "goals":        "Protein restriction, phosphorus control, glycemic management",
        "difficulty":   "hard",
        "xai_keywords": ["protein", "phosphorus", "potassium", "eGFR", "glycemic"],
    },
    {
        "label":        "Dyslipidemia_Obesity",
        "conditions":   "Dyslipidemia, Obesity",
        "goals":        "LDL reduction, TG reduction, HDL improvement, weight loss",
        "difficulty":   "medium",
        "xai_keywords": ["LDL", "cholesterol", "saturated fat", "omega-3", "fiber"],
    },
    {
        "label":        "Elderly_MultiMorbid",
        "conditions":   "Type 2 Diabetes, Hypertension, Osteoporosis, Sarcopenia",
        "goals":        "Glycemic control, BP management, bone density, muscle preservation",
        "difficulty":   "hard",
        "xai_keywords": ["calcium", "protein", "glycemic", "sodium", "fiber"],
    },
    {
        "label":        "Hypothyroid_Obesity",
        "conditions":   "Hypothyroidism, Obesity, Pre-diabetes",
        "goals":        "Metabolic rate support, weight loss, glycemic control",
        "difficulty":   "medium",
        "xai_keywords": ["iodine", "fiber", "glycemic", "calorie", "metabolism"],
    },
]

QUESTION_TEMPLATES = [
    "Generate a complete Indian daily meal plan with breakfast, lunch, dinner, and two snacks. "
    "Justify each meal selection with clinical reasoning and XAI explanations.",

    "Create a culturally appropriate South Indian meal plan for this patient. "
    "For each food item selected, cite its nutritional values and explain the clinical rationale.",

    "Design a calorie-controlled meal plan (1600–1800 kcal/day) for this patient. "
    "Include macro breakdown and an XAI explanation for each food item selected.",

    "Suggest a high-fiber, low-glycemic Indian meal plan addressing all the patient's conditions. "
    "Explain why each item is suitable given the patient's biomarkers.",

    "Create a 7-day rotating Indian meal plan addressing all conditions simultaneously. "
    "Cite nutritional values from retrieved food items and provide XAI explanations.",
]

# ──────────────────────────────────────────────────────────────────────────────
# Biomarker generators — realistic randomised values per condition
# ──────────────────────────────────────────────────────────────────────────────
def gen_biomarkers(label: str) -> str:
    g = random.choice(["Male", "Female"])

    if label == "T2D_Simple":
        return (
            f"Age: {random.randint(35, 70)}, {g} | "
            f"BMI: {round(random.uniform(26, 34), 1)} (Overweight/Obese) | "
            f"HbA1c: {round(random.uniform(7.0, 10.0), 1)}% | "
            f"FBG: {random.randint(130, 220)} mg/dL | "
            f"Uric Acid: {round(random.uniform(4.5, 6.5), 1)} mg/dL"
        )
    if label == "T2D_HTN":
        return (
            f"Age: {random.randint(45, 70)}, {g} | "
            f"BMI: {round(random.uniform(27, 35), 1)} (Obese) | "
            f"HbA1c: {round(random.uniform(7.5, 9.5), 1)}% | "
            f"BP: {random.randint(145, 170)}/{random.randint(90, 105)} mmHg | "
            f"FBG: {random.randint(140, 210)} mg/dL | "
            f"LDL: {random.randint(130, 180)} mg/dL"
        )
    if label == "MetSyn_Full":
        return (
            f"Age: {random.randint(40, 65)}, {g} | "
            f"BMI: {round(random.uniform(32, 42), 1)} (Obese Class II/III) | "
            f"HbA1c: {round(random.uniform(7.5, 9.5), 1)}% | "
            f"BP: {random.randint(150, 175)}/{random.randint(92, 108)} mmHg | "
            f"LDL: {random.randint(150, 220)} mg/dL | "
            f"TG: {random.randint(200, 350)} mg/dL | "
            f"HDL: {random.randint(28, 42)} mg/dL"
        )
    if label == "PCOS_PreDiabetes":
        return (
            f"Age: {random.randint(22, 40)}, Female | "
            f"BMI: {round(random.uniform(28, 38), 1)} (Obese) | "
            f"HbA1c: {round(random.uniform(5.8, 6.4), 1)}% (Pre-diabetes) | "
            f"BP: {random.randint(125, 140)}/{random.randint(82, 92)} mmHg | "
            f"LDL: {random.randint(120, 170)} mg/dL | "
            f"TG: {random.randint(160, 250)} mg/dL | "
            f"Uric Acid: {round(random.uniform(4.5, 6.5), 1)} mg/dL"
        )
    if label == "HTN_Hyperuricemia":
        return (
            f"Age: {random.randint(50, 70)}, {g} | "
            f"BMI: {round(random.uniform(24, 30), 1)} | "
            f"BP: {random.randint(148, 168)}/{random.randint(95, 108)} mmHg | "
            f"Uric Acid: {round(random.uniform(7.5, 10.5), 1)} mg/dL | "
            f"Creatinine: {round(random.uniform(1.0, 1.6), 1)} mg/dL | "
            f"eGFR: {random.randint(55, 72)} mL/min/1.73m²"
        )
    if label == "T2D_HighCholesterol":
        return (
            f"Age: {random.randint(40, 65)}, {g} | "
            f"BMI: {round(random.uniform(26, 33), 1)} | "
            f"HbA1c: {round(random.uniform(7.0, 8.5), 1)}% | "
            f"LDL: {random.randint(160, 240)} mg/dL | "
            f"TG: {random.randint(180, 280)} mg/dL | "
            f"HDL: {random.randint(32, 45)} mg/dL"
        )
    if label == "CKD_T2D":
        return (
            f"Age: {random.randint(50, 70)}, {g} | "
            f"BMI: {round(random.uniform(24, 32), 1)} | "
            f"HbA1c: {round(random.uniform(7.0, 9.0), 1)}% | "
            f"eGFR: {random.randint(30, 44)} mL/min/1.73m² (CKD Stage 3) | "
            f"Serum Creatinine: {round(random.uniform(1.8, 3.2), 1)} mg/dL | "
            f"Potassium: {round(random.uniform(4.5, 5.8), 1)} mEq/L | "
            f"Phosphorus: {random.randint(4, 6)} mg/dL"
        )
    if label == "Dyslipidemia_Obesity":
        return (
            f"Age: {random.randint(35, 60)}, {g} | "
            f"BMI: {round(random.uniform(30, 40), 1)} (Obese) | "
            f"LDL: {random.randint(160, 240)} mg/dL | "
            f"TG: {random.randint(220, 400)} mg/dL | "
            f"HDL: {random.randint(28, 38)} mg/dL | "
            f"BP: {random.randint(125, 145)}/{random.randint(82, 95)} mmHg"
        )
    if label == "Elderly_MultiMorbid":
        return (
            f"Age: {random.randint(68, 82)}, {g} | "
            f"BMI: {round(random.uniform(22, 28), 1)} | "
            f"HbA1c: {round(random.uniform(7.0, 8.5), 1)}% | "
            f"BP: {random.randint(145, 165)}/{random.randint(88, 100)} mmHg | "
            f"Serum Calcium: {round(random.uniform(8.0, 9.0), 1)} mg/dL | "
            f"Albumin: {round(random.uniform(3.2, 3.8), 1)} g/dL | "
            f"eGFR: {random.randint(55, 75)} mL/min/1.73m²"
        )
    if label == "Hypothyroid_Obesity":
        return (
            f"Age: {random.randint(30, 55)}, Female | "
            f"BMI: {round(random.uniform(32, 42), 1)} (Obese) | "
            f"TSH: {round(random.uniform(5.5, 12.0), 2)} mIU/L | "
            f"Free T4: {round(random.uniform(0.6, 0.9), 2)} ng/dL | "
            f"HbA1c: {round(random.uniform(5.8, 6.5), 1)}% | "
            f"LDL: {random.randint(140, 200)} mg/dL"
        )
    return "Unknown profile"


# ──────────────────────────────────────────────────────────────────────────────
# Profile generation  (50 = 5 questions × 10 conditions)
# ──────────────────────────────────────────────────────────────────────────────
def generate_profiles(seed: int = 42) -> list:
    random.seed(seed)
    profiles = []
    pid = 1
    for q_idx, question in enumerate(QUESTION_TEMPLATES, start=1):
        for c_cfg in CONDITION_CONFIGS:
            profiles.append({
                "patient_id":      f"P{pid:02d}",
                "question_id":     f"P{pid:02d}_MEAL_Q{q_idx}",
                "category":        "mealplanning",
                "condition_label": c_cfg["label"],
                "conditions":      c_cfg["conditions"],
                "goals":           c_cfg["goals"],
                "difficulty":      c_cfg["difficulty"],
                "question":        question,
                "patient_profile": gen_biomarkers(c_cfg["label"]),
                "xai_keywords":    c_cfg["xai_keywords"],
            })
            pid += 1
    return profiles


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Generate 50 patient profiles for SETNF evaluation"
    )
    parser.add_argument("--seed",   type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--output", default="patient_profiles_50.json",
                        help="Output JSON file (default: patient_profiles_50.json)")
    args = parser.parse_args()

    profiles = generate_profiles(seed=args.seed)

    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(profiles, f, indent=2)

    from collections import Counter
    cond_counts = Counter(p["condition_label"] for p in profiles)
    diff_counts = Counter(p["difficulty"]       for p in profiles)

    print(f"✅  Generated {len(profiles)} patient profiles  →  {output_path}")
    print(f"\nCondition distribution:")
    for cond, n in sorted(cond_counts.items()):
        print(f"  {cond:<28}  ×{n}")
    print(f"\nDifficulty:  medium={diff_counts['medium']}  |  hard={diff_counts['hard']}")
    print(f"\nSample P01:")
    print(f"  Profile : {profiles[0]['patient_profile']}")
    print(f"  Question: {profiles[0]['question'][:90]}...")


if __name__ == "__main__":
    main()
