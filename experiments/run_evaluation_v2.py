#!/usr/bin/env python3
"""
run_evaluation.py — SETNF Comparative SLM Evaluation
=======================================================
Runs all 4 SLMs automatically in one command:
  python experiments/run_evaluation.py

Outputs:
  data/evaluation/results/results_phi-3.5-mini.json
  data/evaluation/results/results_phi-4-mini.json
  data/evaluation/results/results_qwen2.5-3b.json
  data/evaluation/results/results_llama-3.2-3b.json
"""

import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGINGFACE_HUB_DISABLE_SYMLINKS"] = "1"
if os.environ.get("TRANSFORMERS_CACHE") and not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = os.environ["TRANSFORMERS_CACHE"]
# Permanently silence the TRANSFORMERS_CACHE warning
os.environ["TRANSFORMERS_CACHE"] = os.environ.get("HF_HOME", os.environ.get("TRANSFORMERS_CACHE", ""))

import json
import time
import logging
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import ollama

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("setnf.eval")

# ── Paths & Config ────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent.parent
MODEL_DIR       = BASE_DIR / "models_cache" / "bge-m3"
RESULTS_DIR     = BASE_DIR / "data" / "evaluation" / "results"
QUESTIONS_FILE  = BASE_DIR / "data" / "evaluation" / "questions.json"

QDRANT_HOST     = "localhost"
QDRANT_PORT     = 6333
COLLECTION_NAME = "setnf_nutrition"
EMBED_BATCH     = 32
MAX_TEXT_LEN    = 8192
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

# ── 4 SLMs to evaluate ────────────────────────────────────────────────────────
MODELS = {
    "phi-3.5-mini":  "phi3.5",
    "phi-4-mini":    "phi4-mini",
    "qwen2.5-3b":    "qwen2.5:3b",
    "llama-3.2-3b":  "llama3.2:3b",
}

# ── Chain-of-Thought + XAI Prompt Template ────────────────────────────────────
PROMPT_TEMPLATE = """You are an expert clinical nutritionist specializing in metabolic disorders.

Patient Profile:
{patient_profile}

Nutritional Context from IFCT/INDB Database (verified sources):
{rag_context}

Task:
1. Analyze the patient's metabolic risks step by step.
2. Identify dietary constraints based on the conditions.
3. Select appropriate meals justified by clinical reasoning.
4. Ensure calorie deficit for weight loss where applicable.
5. For each meal, provide XAI Explanation linking nutrients to the patient's conditions.

Think step-by-step. Use this exact format:

Step 1: Identify Conditions
[list each condition and dietary implication]

Step 2: Define Constraints
[list what to avoid and what to prefer]

Step 3: Meal Selection Reasoning
[for each meal: name → reason with specific nutrient values]

Step 4: Final Meal Plan
[structured meal plan with nutrients and XAI Explanation per meal]

Question: {question}"""

# ── Patient profiles (10 patients) ───────────────────────────────────────────
PATIENT_PROFILES = {
    "P1": """Age: 55, Male | BMI: 31 (Obese) | HbA1c: 8.2% | BP: 150/95 mmHg
LDL: 160 mg/dL | TG: 220 mg/dL | HDL: 38 mg/dL | Uric Acid: 6.5 mg/dL
Conditions: Type 2 Diabetes + Hypertension + Obesity + Dyslipidemia
Goal: Glycemic control + BP reduction + weight loss""",

    "P2": """Age: 30, Female | BMI: 33 (Obese) | HbA1c: 6.4% (Pre-diabetes)
BP: 130/85 | LDL: 140 | TG: 180 | Uric Acid: 5.8
Conditions: PCOS + Pre-diabetes + Obesity
Goal: Insulin sensitivity + hormonal balance + weight loss""",

    "P3": """Age: 60 | BMI: 27 | BP: 155/100 | Uric Acid: 8.5 mg/dL
Conditions: Hypertension + Hyperuricemia (Gout risk)
Goal: BP control + uric acid reduction""",

    "P4": """Age: 48 | BMI: 29 | HbA1c: 7.5% | LDL: 180 mg/dL
Conditions: Type 2 Diabetes + High Cholesterol
Goal: Glycemic control + LDL reduction""",

    "P5": """BMI: 34 | Uric Acid: 9.2 mg/dL
Conditions: Obesity + Hyperuricemia + Dyslipidemia
Goal: Weight loss + uric acid control + lipid management""",

    "P6": """BMI: 32 | BP: 160/100 mmHg
Conditions: Hypertension + Obesity
Goal: BP control + weight loss""",

    "P7": """HbA1c: 8.8% | Uric Acid: 8.9 mg/dL
Conditions: Type 2 Diabetes + Hyperuricemia + Dyslipidemia
Goal: Glycemic control + gout prevention + lipid management""",

    "P8": """HbA1c: 6.2% | LDL: 155 mg/dL
Conditions: Pre-diabetes + High Cholesterol
Goal: Prevent diabetes progression + LDL reduction""",

    "P9": """BMI: 35 | BP: 150/95 mmHg
Conditions: Obesity + Hypertension + Borderline Diabetes
Goal: Weight loss + BP control + diabetes prevention""",

    "P10": """BMI: 36 | HbA1c: 7.9% | BP: 155/98 mmHg
Conditions: Full Metabolic Syndrome (Obesity + Diabetes + HTN + Dyslipidemia)
Goal: Comprehensive metabolic management""",
}

# ── Default questions (if questions.json not found) ───────────────────────────
DEFAULT_QUESTIONS = [
    {
        "id": "P1_MEAL_PLANNING",
        "patient_id": "P1",
        "category": "meal_planning",
        "difficulty": "medium",
        "question": "Generate a complete daily meal plan with breakfast, lunch, dinner, and snacks. Justify each meal selection with clinical reasoning and XAI explanations.",
        "filters": {
            "chunk_types": ["summary", "macros"],
            "is_diabetes_friendly": True,
            "is_low_sodium": True,
        },
        "reference_cot_steps": ["Step 1", "Step 2", "Step 3", "Step 4"],
        "reference_xai_keywords": ["HbA1c", "glycemic", "sodium", "fiber", "omega-3"],
    },
    {
        "id": "P2_MEAL_PLANNING",
        "patient_id": "P2",
        "category": "meal_planning",
        "difficulty": "hard",
        "question": "Generate a PCOS-friendly meal plan focusing on insulin sensitivity and hormonal balance.",
        "filters": {
            "chunk_types": ["summary", "macros"],
            "is_diabetes_friendly": True,
            "is_high_protein": True,
        },
        "reference_cot_steps": ["Step 1", "Step 2", "Step 3", "Step 4"],
        "reference_xai_keywords": ["insulin", "PCOS", "protein", "GI", "fiber"],
    },
    {
        "id": "P3_MEAL_PLANNING",
        "patient_id": "P3",
        "category": "meal_planning",
        "difficulty": "medium",
        "question": "Create a meal plan for hypertension and hyperuricemia. Avoid purine-rich foods.",
        "filters": {
            "chunk_types": ["summary", "macros"],
            "is_low_sodium": True,
            "is_vegetarian": True,
        },
        "reference_cot_steps": ["Step 1", "Step 2", "Step 3", "Step 4"],
        "reference_xai_keywords": ["sodium", "purine", "uric acid", "potassium", "DASH"],
    },
    {
        "id": "P4_MEAL_PLANNING",
        "patient_id": "P4",
        "category": "meal_planning",
        "difficulty": "medium",
        "question": "Suggest a meal plan for a diabetic patient with high LDL cholesterol.",
        "filters": {
            "chunk_types": ["summary", "macros"],
            "is_diabetes_friendly": True,
            "is_high_fiber": True,
        },
        "reference_cot_steps": ["Step 1", "Step 2", "Step 3", "Step 4"],
        "reference_xai_keywords": ["LDL", "cholesterol", "fiber", "glycemic", "saturated fat"],
    },
    {
        "id": "P10_MEAL_PLANNING",
        "patient_id": "P10",
        "category": "meal_planning",
        "difficulty": "hard",
        "question": "This patient has full metabolic syndrome. Create a comprehensive meal plan addressing all conditions simultaneously.",
        "filters": {
            "chunk_types": ["summary", "macros"],
            "is_diabetes_friendly": True,
            "is_low_sodium": True,
            "is_high_fiber": True,
        },
        "reference_cot_steps": ["Step 1", "Step 2", "Step 3", "Step 4"],
        "reference_xai_keywords": ["metabolic", "glycemic", "sodium", "fiber", "calorie deficit"],
    },
]


# ── VRAM monitoring ───────────────────────────────────────────────────────────
def get_vram_gb() -> float:
    try:
        from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo
        nvmlInit()
        handle = nvmlDeviceGetHandleByIndex(0)
        info = nvmlDeviceGetMemoryInfo(handle)
        return round(info.used / 1024**3, 2)
    except Exception:
        return -1.0


# ── BGE-M3 Singleton ─────────────────────────────────────────────────────────
_model: BGEM3FlagModel | None = None
_qdrant: QdrantClient | None = None


def get_model() -> BGEM3FlagModel:
    global _model
    if _model is None:
        log.info("Loading BGE-M3 from %s on %s ...", MODEL_DIR, DEVICE)
        _model = BGEM3FlagModel(
            str(MODEL_DIR),
            use_fp16=(DEVICE == "cuda"),
            device=DEVICE,
        )
        log.info("BGE-M3 ready")
    return _model


def get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        log.info("Connecting to Qdrant at %s:%d ...", QDRANT_HOST, QDRANT_PORT)
        _qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=60)
        _qdrant.get_collections()
        log.info("Qdrant connected")
    return _qdrant


# ── Retrieval ─────────────────────────────────────────────────────────────────
def build_filter(q_filters: dict) -> Filter | None:
    conditions = []

    chunk_types = q_filters.get("chunk_types", [])
    if chunk_types:
        conditions.append(FieldCondition(
            key="chunk_type",
            match=MatchValue(value=chunk_types[0])
        ))

    bool_keys = [
        "is_diabetes_friendly", "is_low_sodium", "is_high_fiber",
        "is_high_protein", "is_vegetarian", "is_low_calorie",
    ]
    for key in bool_keys:
        if q_filters.get(key) is True:
            conditions.append(FieldCondition(key=key, match=MatchValue(value=True)))

    return Filter(must=conditions) if conditions else None


def retrieve_context(query: str, q_filters: dict, top_k: int = 5) -> str:
    model   = get_model()
    client  = get_qdrant()

    out = model.encode(
        [query],
        batch_size=EMBED_BATCH,
        max_length=MAX_TEXT_LEN,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    vec = np.array(out["dense_vecs"], dtype=np.float32)[0]

    q_filter = build_filter(q_filters)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec.tolist(),
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    )

    if not response.points:
        return "No relevant nutritional data found in database."

    lines = []
    for i, hit in enumerate(response.points, 1):
        p = hit.payload or {}
        lines.append(
            f"[{i}] {p.get('recipe_name', 'Unknown')} "
            f"({p.get('source', '?')} | {p.get('chunk_type', '?')} | score={hit.score:.3f})"
        )
        text = p.get("text", "")
        lines.append(f"    {text[:500]}")

    return "\n".join(lines)


# ── CoT + XAI scoring helpers ─────────────────────────────────────────────────
def score_cot(response_text: str, expected_steps: list[str]) -> dict:
    steps_found   = [s for s in expected_steps if s in response_text]
    cot_score     = len(steps_found) / len(expected_steps) if expected_steps else 0.0
    return {
        "cot_score":    round(cot_score, 3),
        "steps_found":  steps_found,
        "steps_total":  len(expected_steps),
    }


def score_xai(response_text: str, expected_keywords: list[str]) -> dict:
    text_lower    = response_text.lower()
    kw_found      = [k for k in expected_keywords if k.lower() in text_lower]
    xai_score     = len(kw_found) / len(expected_keywords) if expected_keywords else 0.0
    xai_block     = "XAI Explanation:" in response_text
    return {
        "xai_score":       round(xai_score, 3),
        "xai_block_found": xai_block,
        "keywords_found":  kw_found,
        "keywords_total":  len(expected_keywords),
    }


# ── Run one model against all questions ───────────────────────────────────────
def run_model(model_name: str, questions: list[dict]) -> list[dict]:
    ollama_tag = MODELS[model_name]
    log.info("=" * 60)
    log.info("MODEL: %s  (tag: %s)", model_name, ollama_tag)
    log.info("=" * 60)

    # Verify model is available in Ollama
    try:
        models_available = [m.model for m in ollama.list().models]
        if not any(ollama_tag in m for m in models_available):
            log.warning("Model '%s' not found in Ollama. Pull it with: ollama pull %s", ollama_tag, ollama_tag)
            log.warning("Skipping %s", model_name)
            return []
    except Exception as exc:
        log.error("Cannot connect to Ollama: %s", exc)
        log.error("Start Ollama first: download from https://ollama.com/download")
        return []

    results = []

    for q in questions:
        patient_id      = q.get("patient_id", "P1")
        patient_profile = PATIENT_PROFILES.get(patient_id, "Patient profile not found")

        log.info("  Q: %s | Patient: %s", q["id"], patient_id)

        # 1. Retrieve RAG context
        t_retrieve = time.perf_counter()
        rag_context = retrieve_context(
            query=f"{patient_profile} {q['question']}",
            q_filters=q.get("filters", {}),
            top_k=5,
        )
        retrieve_ms = round((time.perf_counter() - t_retrieve) * 1000, 1)

        # 2. Build prompt
        prompt = PROMPT_TEMPLATE.format(
            patient_profile=patient_profile,
            rag_context=rag_context,
            question=q["question"],
        )

        # 3. Generate
        vram_before = get_vram_gb()
        t_generate  = time.perf_counter()

        try:
            response    = ollama.chat(
                model=ollama_tag,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1, "num_predict": 1024},
            )
            answer      = response["message"]["content"]
        except Exception as exc:
            log.error("    Generation error: %s", exc)
            answer = f"ERROR: {exc}"

        generate_ms  = round((time.perf_counter() - t_generate) * 1000, 1)
        vram_used_gb = round(get_vram_gb() - vram_before, 2)

        # 4. Score CoT + XAI
        cot_scores = score_cot(answer, q.get("reference_cot_steps", []))
        xai_scores = score_xai(answer, q.get("reference_xai_keywords", []))

        result = {
            "model":           model_name,
            "ollama_tag":      ollama_tag,
            "question_id":     q["id"],
            "patient_id":      patient_id,
            "category":        q.get("category", ""),
            "difficulty":      q.get("difficulty", ""),
            "question":        q["question"],
            "patient_profile": patient_profile,
            "rag_context":     rag_context,
            "generated_answer": answer,
            "retrieve_ms":     retrieve_ms,
            "generate_ms":     generate_ms,
            "total_ms":        retrieve_ms + generate_ms,
            "vram_delta_gb":   vram_used_gb,
            "answer_length":   len(answer),
            **cot_scores,
            **xai_scores,
        }

        results.append(result)
        log.info(
            "    ✅ done | CoT=%.2f | XAI=%.2f | %dms | VRAM Δ%.1fGB",
            cot_scores["cot_score"],
            xai_scores["xai_score"],
            result["total_ms"],
            vram_used_gb,
        )

    return results


# ── Save results ──────────────────────────────────────────────────────────────
def save_results(model_name: str, results: list[dict]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace(".", "_").replace("/", "_")
    out_path  = RESULTS_DIR / f"results_{safe_name}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("💾 Saved %d results → %s", len(results), out_path)
    return out_path


# ── Load questions ────────────────────────────────────────────────────────────
def load_questions() -> list[dict]:
    if QUESTIONS_FILE.exists():
        log.info("Loading questions from %s", QUESTIONS_FILE)
        return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    else:
        log.warning("questions.json not found at %s", QUESTIONS_FILE)
        log.warning("Using built-in default questions (5 patients)")
        return DEFAULT_QUESTIONS


# ── Main — runs ALL 4 models automatically ───────────────────────────────────
def main() -> None:
    print("\n" + "=" * 60)
    print("  SETNF — Comparative SLM Evaluation")
    print("  4 Models × All Questions (CoT + XAI scoring)")
    print("=" * 60)
    print(f"  Device      : {DEVICE}")
    print(f"  Qdrant      : {QDRANT_HOST}:{QDRANT_PORT}  →  {COLLECTION_NAME}")
    print(f"  BGE-M3      : {MODEL_DIR}")
    print(f"  Results dir : {RESULTS_DIR}")
    print(f"  Models      : {', '.join(MODELS.keys())}")

    questions = load_questions()
    print(f"  Questions   : {len(questions)}")
    print("=" * 60 + "\n")

    all_summaries = []

    for model_name in MODELS.keys():
        t0      = time.perf_counter()
        results = run_model(model_name, questions)

        if not results:
            log.warning("No results for %s — skipping", model_name)
            continue

        save_results(model_name, results)
        elapsed = round(time.perf_counter() - t0, 1)

        avg_cot  = round(sum(r["cot_score"]  for r in results) / len(results), 3)
        avg_xai  = round(sum(r["xai_score"]  for r in results) / len(results), 3)
        avg_ms   = round(sum(r["total_ms"]   for r in results) / len(results), 0)
        avg_vram = round(sum(r["vram_delta_gb"] for r in results) / len(results), 2)

        summary = {
            "model":       model_name,
            "questions":   len(results),
            "avg_cot":     avg_cot,
            "avg_xai":     avg_xai,
            "avg_ms":      avg_ms,
            "avg_vram_gb": avg_vram,
            "elapsed_s":   elapsed,
        }
        all_summaries.append(summary)

        print(f"\n  {'─'*55}")
        print(f"  ✅ {model_name} COMPLETE")
        print(f"     CoT Score : {avg_cot:.3f}  |  XAI Score : {avg_xai:.3f}")
        print(f"     Avg time  : {avg_ms:.0f}ms/Q  |  VRAM Δ: {avg_vram:.1f}GB")
        print(f"     Elapsed   : {elapsed}s for {len(results)} questions")
        print(f"  {'─'*55}\n")

    # Final summary table
    print("\n" + "=" * 60)
    print("  FINAL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Model':<20} {'CoT':>6} {'XAI':>6} {'ms/Q':>7} {'VRAM':>7}")
    print(f"  {'─'*50}")
    for s in sorted(all_summaries, key=lambda x: x["avg_cot"], reverse=True):
        print(
            f"  {s['model']:<20} {s['avg_cot']:>6.3f} {s['avg_xai']:>6.3f}"
            f" {s['avg_ms']:>7.0f} {s['avg_vram_gb']:>6.1f}GB"
        )
    print("=" * 60)

    # Save summary
    summary_path = RESULTS_DIR / "comparison_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    log.info("📊 Summary saved → %s", summary_path)
    print(f"\n  Next step: python experiments/analyze_results.py")


if __name__ == "__main__":
    main()
