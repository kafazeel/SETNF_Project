"""
evaluate_50.py
==============
SETNF 50-patient meal plan evaluator — all four models.

Fixes applied vs. original run_evaluation_final.py:
  Fix 1 — TRANSFORMERS_CACHE FutureWarning: mirror to HF_HOME at startup
  Fix 2 — Windows symlink warning: suppressed via HF_HUB_DISABLE_SYMLINKS_WARNING
  Fix 3 — FlagModel.encode() kwarg crash: normalize_embeddings set at init, NOT in encode()
  Fix 4 — client.search() AttributeError: replaced with client.query_points()
  Fix 5 — Crash-safe writes: results flushed to disk after every single record
  Fix 6 — --resume flag: skips already-completed model::question_id pairs

Model registry (friendly name -> Ollama tag):
    phi-3.5-mini   ->  phi3.5
    phi-4-mini     ->  phi4-mini
    qwen2.5-3b     ->  qwen2.5:3b
    llama-3.2-3b   ->  llama3.2:3b

Usage
-----
    # Run all four models (default)
    python evaluate_50.py

    # Run specific models only
    python evaluate_50.py --models phi-4-mini qwen2.5-3b

    # Resume an interrupted run (skips already-completed records)
    python evaluate_50.py --resume

    # Full options
    python evaluate_50.py \
        --models phi-3.5-mini phi-4-mini qwen2.5-3b llama-3.2-3b \
        --profiles patient_profiles_50.json \
        --output results_50patients.json \
        --summary-output summary_50patients.json \
        --qdrant-url http://localhost:6333 \
        --collection setnf_nutrition \
        --top-k 5 \
        --embed-model BAAI/bge-large-en-v1.5 \
        --resume

Outputs
-------
    results_50patients.json   — full per-profile record for every model
    summary_50patients.json   — aggregate metrics (per model + per condition)
"""

# ── Fix 1 & 2: Suppress warnings BEFORE any heavy imports ────────────────────
import os
import warnings

# Mirror TRANSFORMERS_CACHE → HF_HOME to silence FutureWarning in transformers v4
if "TRANSFORMERS_CACHE" in os.environ and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = os.environ["TRANSFORMERS_CACHE"]

# Suppress Windows symlink warning from huggingface_hub
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning,   module="huggingface_hub")

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np  # for defensive L2 normalisation (Fix 3)


# ──────────────────────────────────────────────────────────────────────────────
# Model registry  (friendly name -> Ollama tag)
# ──────────────────────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "phi-3.5-mini": "phi3.5",
    "phi-4-mini":   "phi4-mini",
    "qwen2.5-3b":   "qwen2.5:3b",
    "llama-3.2-3b": "llama3.2:3b",
}


# ──────────────────────────────────────────────────────────────────────────────
# CLI arguments
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="SETNF 50-patient meal plan evaluator — all four models"
    )
    p.add_argument(
        "--models", nargs="+",
        default=list(MODEL_REGISTRY.keys()),
        choices=list(MODEL_REGISTRY.keys()),
        help="Friendly model names to evaluate (space-separated). Default: all four.",
    )
    p.add_argument(
        "--profiles", default="patient_profiles_50.json",
        help="Path to patient profiles JSON (default: patient_profiles_50.json)",
    )
    p.add_argument(
        "--output", default="results_50patients.json",
        help="Output path for full results (default: results_50patients.json)",
    )
    p.add_argument(
        "--summary-output", default="summary_50patients.json",
        help="Output path for summary metrics (default: summary_50patients.json)",
    )
    p.add_argument(
        "--qdrant-url", default="http://localhost:6333",
        help="Qdrant server URL (default: http://localhost:6333)",
    )
    p.add_argument(
        "--collection", default="setnf_nutrition",
        help="Qdrant collection name (default: setnf_nutrition)",
    )
    p.add_argument(
        "--top-k", type=int, default=5,
        help="Number of RAG hits to retrieve per query (default: 5)",
    )
    p.add_argument(
        "--embed-model", default="BAAI/bge-large-en-v1.5",
        help="HuggingFace embedding model ID (default: BAAI/bge-large-en-v1.5)",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Skip already-completed records in the output file",
    )
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Fix 3: Embedding helpers — normalize at init, NOT in encode()
# ──────────────────────────────────────────────────────────────────────────────
def load_embed_model(model_id: str):
    """
    Load FlagModel with normalize_embeddings=True at CONSTRUCTION time.

    FlagEmbedding's FlagModel.encode() does NOT accept normalize_embeddings
    as a keyword argument — passing it there raises TypeError.
    Setting it at __init__ is the correct API.
    """
    from FlagEmbedding import FlagModel
    return FlagModel(
        model_id,
        use_fp16=True,
        normalize_embeddings=True,   # <-- correct location
    )


def encode_query(embed_model, text: str) -> list:
    """
    Encode a single query string and return a unit-norm float list.

    Calls encode() with NO keyword arguments beyond the text list,
    then applies a defensive numpy L2 normalisation as a safety guard.
    """
    vec = embed_model.encode([text])[0]          # shape: (dim,)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


# ──────────────────────────────────────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────────────────────────────────────
COT_STEPS = ["Step 1", "Step 2", "Step 3", "Step 4"]

XAI_KEYWORDS_BY_CONDITION = {
    "T2D":          ["glycemic", "HbA1c", "insulin", "fiber", "GI"],
    "HTN":          ["sodium", "potassium", "DASH", "blood pressure", "hypertension"],
    "PCOS":         ["insulin", "PCOS", "hormonal", "androgen", "fiber"],
    "MetSyn":       ["metabolic", "glycemic", "sodium", "fiber", "calorie deficit"],
    "Dyslipidemia": ["LDL", "cholesterol", "saturated fat", "omega-3", "fiber"],
    "Hyperuricemia":["uric acid", "purine", "gout", "fructose", "hydration"],
    "CKD":          ["protein", "phosphorus", "potassium", "eGFR", "creatinine"],
    "GDM":          ["glycemic", "fetal", "carbohydrate", "insulin", "fiber"],
    "Osteoporosis": ["calcium", "vitamin D", "bone", "phosphorus", "protein"],
    "Thyroid":      ["iodine", "selenium", "goitrogen", "TSH", "metabolism"],
}


def get_xai_keywords(condition_label: str) -> list:
    for key, kws in XAI_KEYWORDS_BY_CONDITION.items():
        if key.lower() in condition_label.lower():
            return kws
    return ["glycemic", "fiber", "sodium", "protein", "calorie"]


def score_cot(answer: str) -> dict:
    found = [s for s in COT_STEPS if s in answer]
    return {
        "cot_score":   round(len(found) / len(COT_STEPS), 2),
        "steps_found": found,
        "steps_total": len(COT_STEPS),
    }


def score_xai(answer: str, keywords: list) -> dict:
    found = [kw for kw in keywords if kw.lower() in answer.lower()]
    xai_block = bool(re.search(
        r"XAI\s+Explanation|XAI:|Explainability|Clinical\s+Reasoning",
        answer, re.IGNORECASE,
    ))
    return {
        "xai_score":       round(len(found) / max(len(keywords), 1), 2),
        "xai_block_found": xai_block,
        "keywords_found":  found,
        "keywords_total":  len(keywords),
    }


def score_rag_faithfulness(answer: str, rag_context: str) -> float:
    """Fraction of INDB/IFCT recipe codes from context that appear in the answer."""
    codes = re.findall(r'\b[A-Z]{2,5}\d{3,4}\b', rag_context)
    if not codes:
        return 0.0
    cited = sum(1 for c in codes if c in answer)
    return round(cited / len(codes), 2)


def build_scores(answer: str, rag_context: str, xai_keywords: list) -> dict:
    scores = {}
    scores.update(score_cot(answer))
    scores.update(score_xai(answer, xai_keywords))
    scores["rag_faithfulness"] = score_rag_faithfulness(answer, rag_context)
    scores["answer_length"]    = len(answer)
    return scores


# ──────────────────────────────────────────────────────────────────────────────
# Prompt
# ──────────────────────────────────────────────────────────────────────────────
def build_prompt(profile: dict, rag_context: str) -> str:
    return f"""You are a clinical nutrition AI specialised in Indian dietary patterns.

Patient Profile:
{profile['patient_profile']}

Conditions: {profile['conditions']}
Therapeutic Goals: {profile['goals']}

Retrieved Food Items from SETNF Nutrition Database (RAG context):
{rag_context}

Task: {profile['question']}

IMPORTANT INSTRUCTIONS:
- Use ONLY the food items provided in the RAG context above.
- Do NOT suggest foods not present in the retrieved list.
- Structure your response using exactly these 4 steps:

Step 1 — Identify Conditions:
  List each condition and its specific dietary implications.

Step 2 — Define Constraints:
  List foods/nutrients to AVOID and foods/nutrients to PREFER for this patient.

Step 3 — Meal Selection Reasoning:
  For each selected food item, state:
    - Food name and INDB/IFCT recipe code (if available)
    - Key nutrient values (from retrieved context)
    - Clinical reasoning linking the nutrients to the patient's conditions

Step 4 — Final Meal Plan with XAI Explanation:
  Present the full day meal plan. For each meal slot, include:
    XAI Explanation: [Direct link between this food's nutrients and the patient's biomarkers]
"""


# ──────────────────────────────────────────────────────────────────────────────
# Fix 4: RAG retrieval — uses query_points(), NOT the removed client.search()
# ──────────────────────────────────────────────────────────────────────────────
def retrieve_context(
    profile: dict,
    embed_model,
    qdrant_client,
    collection: str,
    top_k: int,
) -> tuple:
    query_text = (
        f"{profile['question']} "
        f"{profile['patient_profile']} "
        f"Conditions: {profile['conditions']}. "
        f"Goals: {profile['goals']}"
    )

    t0 = time.perf_counter()
    query_vec = encode_query(embed_model, query_text)

    # Fix 4: query_points() is the current Qdrant Python client API
    hits = qdrant_client.query_points(
        collection_name=collection,
        query=query_vec,
        limit=top_k,
        with_payload=True,
    ).points
    retrieve_ms = (time.perf_counter() - t0) * 1000

    lines = []
    for i, h in enumerate(hits, 1):
        pl = h.payload
        lines.append(
            f"{i}. {pl.get('food_name', 'Unknown')} "
            f"[{pl.get('source', '')}] "
            f"score={h.score:.3f}\n"
            f"   {pl.get('text', '')[:350]}"
        )
    return "\n".join(lines), round(retrieve_ms, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Summary builder
# ──────────────────────────────────────────────────────────────────────────────
def build_summary(results: list) -> dict:
    by_model: dict = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)

    summary: dict = {}
    for model_name, recs in by_model.items():
        n = len(recs)
        entry = {
            "model_name":           model_name,
            "ollama_tag":           MODEL_REGISTRY.get(model_name, model_name),
            "n":                    n,
            "avg_cot_score":        round(sum(r["cot_score"]        for r in recs) / n, 3),
            "avg_xai_score":        round(sum(r["xai_score"]        for r in recs) / n, 3),
            "avg_rag_faithfulness": round(sum(r["rag_faithfulness"] for r in recs) / n, 3),
            "xai_block_rate":       round(sum(1 for r in recs if r["xai_block_found"]) / n, 3),
            "avg_answer_length":    round(sum(r["answer_length"]    for r in recs) / n, 1),
            "avg_total_ms":         round(sum(r["total_ms"]         for r in recs) / n, 1),
            "per_condition":        {},
        }

        by_cond: dict = {}
        for r in recs:
            by_cond.setdefault(r["condition_label"], []).append(r)

        for cond, c_recs in sorted(by_cond.items()):
            cn = len(c_recs)
            entry["per_condition"][cond] = {
                "n":       cn,
                "avg_cot": round(sum(r["cot_score"]        for r in c_recs) / cn, 3),
                "avg_xai": round(sum(r["xai_score"]        for r in c_recs) / cn, 3),
                "avg_raf": round(sum(r["rag_faithfulness"] for r in c_recs) / cn, 3),
                "avg_ms":  round(sum(r["total_ms"]         for r in c_recs) / cn, 1),
            }

        summary[model_name] = entry
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Load patient profiles ─────────────────────────────────────────────────
    profiles_path = Path(args.profiles)
    if not profiles_path.exists():
        raise FileNotFoundError(
            f"Profile file not found: {profiles_path}\n"
            "Run first:  python generate_patient_profiles.py"
        )
    with open(profiles_path) as f:
        profiles: list = json.load(f)
    print(f"✅  Loaded {len(profiles)} patient profiles  ←  {profiles_path}")

    # ── Fix 6: Resume — load already-completed records ────────────────────────
    output_path = Path(args.output)
    results: list = []
    completed_keys: set = set()
    if args.resume and output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        completed_keys = {f"{r['model']}::{r['question_id']}" for r in results}
        print(f"↩️   Resuming — {len(completed_keys)} records already done")

    # ── Initialise shared components ──────────────────────────────────────────
    print(f"\n📦  Loading embedding model: {args.embed_model}")
    embed_model = load_embed_model(args.embed_model)

    print(f"🔌  Connecting to Qdrant at {args.qdrant_url}  "
          f"(collection: {args.collection})")
    from qdrant_client import QdrantClient
    qdrant_client = QdrantClient(url=args.qdrant_url)

    from ollama import Client as OllamaClient
    ollama_client = OllamaClient()

    # ── Experiment plan ───────────────────────────────────────────────────────
    total_tasks = len(args.models) * len(profiles)
    print(f"\n📋  Experiment plan")
    for m in args.models:
        print(f"    Model: {m:<18}  (Ollama tag: {MODEL_REGISTRY[m]})")
    print(f"    Profiles : {len(profiles)}")
    print(f"    Total    : {total_tasks} inference calls")
    print(f"    Top-K    : {args.top_k}\n")

    # ── Evaluation loop ───────────────────────────────────────────────────────
    task_idx = 0

    for model_name in args.models:
        ollama_tag = MODEL_REGISTRY[model_name]

        print(f"\n{'═' * 68}")
        print(f"  Model  : {model_name}  (Ollama tag: {ollama_tag})")
        print(f"  Profiles: {len(profiles)}   Top-K: {args.top_k}")
        print(f"{'═' * 68}")

        model_done    = 0
        model_skipped = 0

        for profile in profiles:
            task_idx += 1
            key = f"{model_name}::{profile['question_id']}"

            if key in completed_keys:
                model_skipped += 1
                print(
                    f"  [{task_idx:04d}/{total_tasks}]  ⏭  "
                    f"{profile['patient_id']}  {profile['condition_label']}"
                )
                continue

            diff_badge = "🔴" if profile.get("difficulty") == "hard" else "🟡"
            print(
                f"  [{task_idx:04d}/{total_tasks}]  {diff_badge}  "
                f"{profile['patient_id']}  {profile['condition_label']:<28}",
                end="  ", flush=True,
            )

            # ── 1. RAG retrieval ──────────────────────────────────────────────
            try:
                rag_context, retrieve_ms = retrieve_context(
                    profile, embed_model, qdrant_client,
                    args.collection, args.top_k,
                )
            except Exception as exc:
                print(f"❌  RAG error: {exc}")
                continue

            # ── 2. Generate ───────────────────────────────────────────────────
            prompt  = build_prompt(profile, rag_context)
            t_gen   = time.perf_counter()
            try:
                response    = ollama_client.chat(
                    model=ollama_tag,
                    messages=[{"role": "user", "content": prompt}],
                )
                generate_ms = round((time.perf_counter() - t_gen) * 1000, 1)
                answer      = response["message"]["content"]
            except Exception as exc:
                print(f"❌  Generation error: {exc}")
                continue

            # ── 3. Score ──────────────────────────────────────────────────────
            xai_keywords = profile.get(
                "xai_keywords",
                get_xai_keywords(profile["condition_label"]),
            )
            scores = build_scores(answer, rag_context, xai_keywords)

            # ── 4. Build and store record ─────────────────────────────────────
            record = {
                "model":            model_name,
                "ollama_tag":       ollama_tag,
                "question_id":      profile["question_id"],
                "patient_id":       profile["patient_id"],
                "category":         profile.get("category", ""),
                "condition_label":  profile["condition_label"],
                "conditions":       profile["conditions"],
                "goals":            profile["goals"],
                "difficulty":       profile.get("difficulty", "medium"),
                "question":         profile["question"],
                "patient_profile":  profile["patient_profile"],
                "rag_context":      rag_context,
                "generated_answer": answer,
                "retrieve_ms":      retrieve_ms,
                "generate_ms":      generate_ms,
                "total_ms":         round(retrieve_ms + generate_ms, 1),
                **scores,
            }
            results.append(record)
            model_done += 1

            print(
                f"CoT={scores['cot_score']:.2f}  "
                f"XAI={scores['xai_score']:.2f}  "
                f"RAF={scores['rag_faithfulness']:.2f}  "
                f"({round(retrieve_ms + generate_ms):,} ms)"
            )

            # Fix 5: Crash-safe — write after every single record
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)

        print(
            f"\n  ✅  {model_name} done  —  "
            f"{model_done} new  |  {model_skipped} skipped"
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    summary      = build_summary(results)
    summary_path = Path(args.summary_output)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'═' * 68}")
    print(f"  FINAL SUMMARY  ({len(results)} records total)")
    print(f"{'═' * 68}")
    hdr = (
        f"{'Model':<18}  {'Tag':<14}  {'n':>4}  "
        f"{'CoT':>5}  {'XAI':>5}  {'RAF':>5}  "
        f"{'XAI%':>5}  {'Len':>6}  {'ms':>7}"
    )
    print(hdr)
    print("─" * 68)
    for mname, s in summary.items():
        print(
            f"{mname:<18}  {s['ollama_tag']:<14}  {s['n']:>4}  "
            f"{s['avg_cot_score']:>5.3f}  "
            f"{s['avg_xai_score']:>5.3f}  "
            f"{s['avg_rag_faithfulness']:>5.3f}  "
            f"{s['xai_block_rate'] * 100:>4.0f}%  "
            f"{s['avg_answer_length']:>6.0f}  "
            f"{s['avg_total_ms']:>7.0f}"
        )

    print(f"\n✅  Full results  →  {output_path}")
    print(f"✅  Summary       →  {summary_path}")


if __name__ == "__main__":
    main()
