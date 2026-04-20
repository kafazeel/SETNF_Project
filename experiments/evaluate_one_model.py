"""
evaluate_one_model.py  —  SETNF Per-Model Evaluation Script
============================================================
Runs one SLM at a time against 50 patient profiles via RAG (Qdrant + BGE-large).
Saves results after every profile (crash-safe). Supports --resume.

Usage:
------
  python evaluate_one_model.py --model qwen2.5:3b   --label qwen2.5-3b
  python evaluate_one_model.py --model phi4-mini     --label phi-4-mini
  python evaluate_one_model.py --model phi3.5        --label phi-3.5-mini
  python evaluate_one_model.py --model llama3.2:3b   --label llama-3.2-3b

Resume after crash / Ctrl+C:
  python evaluate_one_model.py --model phi4-mini --label phi-4-mini --resume

Merge all results after all models finish:
  python evaluate_one_model.py --merge-only --output-dir results

Arguments:
----------
  --model         Ollama model tag          (required unless --merge-only)
  --label         Short name for filenames  (required unless --merge-only)
  --profiles      Path to patient_profiles_50.json   [default: patient_profiles_50.json]
  --output-dir    Directory for result files          [default: results]
  --collection    Qdrant collection name              [default: setnf_nutrition]
  --qdrant-url    Qdrant server URL                   [default: http://localhost:6333]
  --top-k         RAG retrieval top-K                 [default: 5]
  --num-ctx       Ollama context window tokens        [default: 4096]
  --num-predict   Ollama max generation tokens        [default: 2048]
  --resume        Skip already-completed profiles
  --merge-only    Merge all results_*.json in output-dir into combined_results.json

Output files (in --output-dir):
  results_<label>.json       — all 50 records for this model
  summary_<label>.json       — aggregate CoT / XAI / RAF / latency stats
  combined_results.json      — merged across all models (--merge-only)
  combined_summary.json      — model comparison table  (--merge-only)
"""

import argparse
import numpy as np
import json
import os
import re
import sys
import time
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="SETNF per-model evaluator",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog=__doc__,
)
parser.add_argument("--model",        default=None,  help="Ollama model tag, e.g. qwen2.5:3b")
parser.add_argument("--label",        default=None,  help="Short label for filenames, e.g. qwen2.5-3b")
parser.add_argument("--profiles",     default="patient_profiles_50.json")
parser.add_argument("--output-dir",   default="results")
parser.add_argument("--collection",   default="setnf_nutrition")
parser.add_argument("--qdrant-url",   default="http://localhost:6333")
parser.add_argument("--top-k",        type=int, default=5)
parser.add_argument("--num-ctx",      type=int, default=4096,
                    help="Ollama context window. 4096 prevents runaway generation.")
parser.add_argument("--num-predict",  type=int, default=2048,
                    help="Max tokens the model generates per answer.")
parser.add_argument("--resume",       action="store_true",
                    help="Skip profiles already saved in the output file.")
parser.add_argument("--merge-only",   action="store_true",
                    help="Merge all results_*.json files and exit.")
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# MERGE MODE  —  combine all results_*.json into one file
# ─────────────────────────────────────────────────────────────────────────────
if args.merge_only:
    pattern = re.compile(r"^results_.+\.json$")
    files   = sorted(f for f in os.listdir(args.output_dir) if pattern.match(f))
    if not files:
        print(f"❌  No results_*.json files found in '{args.output_dir}'")
        sys.exit(1)

    combined = []
    for fname in files:
        fpath = os.path.join(args.output_dir, fname)
        with open(fpath) as f:
            records = json.load(f)
        combined.extend(records)
        print(f"  ✅  {fname}  →  {len(records)} records")

    combined_path = os.path.join(args.output_dir, "combined_results.json")
    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"\n✅  Merged {len(combined)} total records  →  {combined_path}")

    # Build comparison summary
    from collections import defaultdict
    summary = defaultdict(lambda: {"n": 0, "cot": [], "xai": [], "raf": [], "ms": []})
    for r in combined:
        m = r.get("model", "unknown")
        summary[m]["n"]   += 1
        summary[m]["cot"].append(r.get("cot_score",  0))
        summary[m]["xai"].append(r.get("xai_score",  0))
        summary[m]["raf"].append(r.get("raf_score",  0))
        summary[m]["ms"].append( r.get("total_ms",   0))

    rows = []
    print(f"\n{'Model':<18} {'n':>4} {'CoT':>6} {'XAI':>6} {'RAF':>6} {'AvgMS':>10}")
    print("-" * 55)
    for model, s in sorted(summary.items()):
        n   = s["n"]
        row = {
            "model":    model,
            "n":        n,
            "avg_cot":  round(sum(s["cot"]) / n, 3),
            "avg_xai":  round(sum(s["xai"]) / n, 3),
            "avg_raf":  round(sum(s["raf"]) / n, 3),
            "avg_ms":   round(sum(s["ms"])  / n, 1),
        }
        rows.append(row)
        print(f"{model:<18} {n:>4} {row['avg_cot']:>6.3f} {row['avg_xai']:>6.3f} "
              f"{row['avg_raf']:>6.3f} {row['avg_ms']:>10,.0f}")

    summary_path = os.path.join(args.output_dir, "combined_summary.json")
    with open(summary_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n✅  Summary  →  {summary_path}")
    sys.exit(0)

# ─────────────────────────────────────────────────────────────────────────────
# VALIDATE required args for normal run
# ─────────────────────────────────────────────────────────────────────────────
if not args.model or not args.label:
    parser.error("--model and --label are required (unless --merge-only).")

output_file  = os.path.join(args.output_dir, f"results_{args.label}.json")
summary_file = os.path.join(args.output_dir, f"summary_{args.label}.json")

# ─────────────────────────────────────────────────────────────────────────────
# RESUME  —  load already-completed profile IDs
# ─────────────────────────────────────────────────────────────────────────────
completed_ids = set()
existing_results = []
if args.resume and os.path.exists(output_file):
    with open(output_file) as f:
        existing_results = json.load(f)
    completed_ids = {r["question_id"] for r in existing_results}
    print(f"▶  Resume: {len(completed_ids)} profiles already done — skipping.")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD PATIENT PROFILES
# ─────────────────────────────────────────────────────────────────────────────
if not os.path.exists(args.profiles):
    print(f"❌  Patient profiles file not found: {args.profiles}")
    print("    Generate it with:  python generate_profiles.py")
    sys.exit(1)

with open(args.profiles) as f:
    all_profiles = json.load(f)

todo = [p for p in all_profiles if p["question_id"] not in completed_ids]
print(f"✅  Loaded {len(all_profiles)} profiles  ({len(todo)} to run, "
      f"{len(completed_ids)} skipped)")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD EMBEDDING MODEL + CONNECT TO QDRANT + OLLAMA
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n📦  Loading embedding model: BAAI/bge-large-en-v1.5")
from FlagEmbedding import FlagModel
embed_model = FlagModel("BAAI/bge-large-en-v1.5", use_fp16=True)

print(f"🔌  Connecting to Qdrant at {args.qdrant_url}  (collection: {args.collection})")
from qdrant_client import QdrantClient
qdrant = QdrantClient(url=args.qdrant_url)

from ollama import Client as OllamaClient
ollama = OllamaClient()

# ─────────────────────────────────────────────────────────────────────────────
# SCORING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
COT_STEPS = ["Step 1", "Step 2", "Step 3", "Step 4"]

XAI_KEYWORDS = {
    "T2D":              ["glycemic", "HbA1c", "insulin", "fiber", "GI"],
    "HTN":              ["sodium", "potassium", "DASH", "blood pressure", "hypertension"],
    "PCOS":             ["insulin", "PCOS", "hormonal", "androgen", "fiber"],
    "MetSyn":           ["metabolic", "glycemic", "sodium", "fiber", "calorie"],
    "HighCholesterol":  ["LDL", "cholesterol", "saturated fat", "omega", "fiber"],
    "Hyperuricemia":    ["uric acid", "purine", "gout", "fructose", "hydration"],
    "CKD":              ["protein", "phosphorus", "potassium", "eGFR", "creatinine"],
    "Elderly":          ["calcium", "protein", "sarcopenia", "vitamin D", "bone"],
    "Hypothyroid":      ["iodine", "metabolism", "TSH", "selenium", "fiber"],
    "Dyslipidemia":     ["LDL", "TG", "HDL", "saturated fat", "fiber"],
}

def get_xai_keywords(condition_label: str) -> list:
    """Return the keyword list that best matches the condition label."""
    for key, kws in XAI_KEYWORDS.items():
        if key.lower() in condition_label.lower():
            return kws
    return ["glycemic", "fiber", "sodium", "protein", "calorie"]  # fallback


def score_raf(answer: str, rag_context: str) -> float:
    """
    RAG Faithfulness score (food-name based).
    Counts how many food names from the retrieved context appear in the answer.
    Parses lines like:  '1. Idli [INDB] score=0.82 — ...'
    """
    food_names = re.findall(r"^\d+\.\s+(.+?)\s+\[", rag_context, re.MULTILINE)
    if not food_names:
        return 0.0
    cited = sum(1 for name in food_names if name.lower().strip() in answer.lower())
    return round(cited / len(food_names), 2)


def score_answer(answer: str, condition_label: str, rag_context: str) -> dict:
    """Return CoT, XAI keyword, XAI block, and RAF scores for one answer."""
    steps_found  = [s for s in COT_STEPS if s in answer]
    keywords     = get_xai_keywords(condition_label)
    found_kws    = [k for k in keywords if k.lower() in answer.lower()]
    xai_block    = bool(re.search(r"XAI Explanation|XAI:|Explainability", answer, re.I))
    raf          = score_raf(answer, rag_context)

    return {
        "cot_score":       round(len(steps_found) / len(COT_STEPS), 2),
        "steps_found":     steps_found,
        "xai_score":       round(len(found_kws) / max(len(keywords), 1), 2),
        "keywords_found":  found_kws,
        "xai_block_found": xai_block,
        "raf_score":       raf,
    }

# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """\
You are a clinical nutrition AI for Indian patients.

Patient Profile:
{patient_profile}

Retrieved Food Items (RAG context):
{rag_context}

Task:
{question}

Respond using this exact 4-step format — do not skip any step:

Step 1 — Identify Conditions:
  List all medical conditions and their key dietary implications.

Step 2 — Define Constraints:
  State what the patient must avoid and what to prioritise, with clinical reasoning.

Step 3 — Meal Selection Reasoning:
  For each food item from the RAG context that you select, cite:
    • Nutrient values (kcal, protein, carbs, fibre, sodium, etc.)
    • Clinical rationale (why this nutrient value matters for THIS patient)

Step 4 — Final Meal Plan with XAI Explanation:
  Present the structured daily meal plan (Breakfast / Morning Snack / Lunch /
  Evening Snack / Dinner). After each meal item, include an XAI Explanation block:
    XAI: <food> selected because <nutrient> supports <clinical goal>.
"""

# ─────────────────────────────────────────────────────────────────────────────
# PROGRESS INDICATOR  (colour-coded by difficulty)
# ─────────────────────────────────────────────────────────────────────────────
DIFFICULTY_ICON = {"hard": "🔴", "medium": "🟡", "easy": "🟢"}

# ─────────────────────────────────────────────────────────────────────────────
# MAIN EVALUATION LOOP
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*68}")
print(f"  Model    : {args.model}  (label: {args.label})")
print(f"  Profiles : {len(todo)}  |  Top-K  : {args.top_k}")
print(f"  num_ctx  : {args.num_ctx}  |  num_predict : {args.num_predict}")
print(f"  Output   : {output_file}")
print(f"  Started  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*68}")

results = list(existing_results)   # seed with any resumed records
total   = len(todo)

for idx, profile in enumerate(todo, start=1):
    icon = DIFFICULTY_ICON.get(profile.get("difficulty", "medium"), "🟡")
    print(
        f"  [{idx:02d}/{total}]  {icon}  "
        f"{profile['patient_id']}  {profile['condition_label']:<28}",
        end=" ", flush=True,
    )

    # ── RAG Retrieval ────────────────────────────────────────────────────────
    t_retrieve_start = time.time()
    query_text  = f"{profile['question']} {profile['patient_profile']}"
    raw_vec     = embed_model.encode([query_text])
    vec_np      = raw_vec[0]
    query_vec   = (vec_np / np.linalg.norm(vec_np)).tolist()

    hits = qdrant.query_points(
        collection_name=args.collection,
        query=query_vec,
        limit=args.top_k,
        with_payload=True,
    ).points
    retrieve_ms = (time.time() - t_retrieve_start) * 1000

    rag_context = "\n".join([
        f"{j+1}. {h.payload.get('food_name', 'Unknown')} "
        f"[{h.payload.get('source', '?')}] score={h.score:.3f} — "
        f"{h.payload.get('text', '')[:300]}"
        for j, h in enumerate(hits)
    ])

    # ── Generation ──────────────────────────────────────────────────────────
    prompt = PROMPT_TEMPLATE.format(
        patient_profile=profile["patient_profile"],
        rag_context=rag_context,
        question=profile["question"],
    )

    t_gen_start = time.time()
    status = "✅"
    try:
        response = ollama.chat(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            options={
                "num_ctx":     args.num_ctx,
                "num_predict": args.num_predict,
            },
        )
        answer = response["message"]["content"]
    except Exception as exc:
        answer = f"[GENERATION ERROR: {exc}]"
        status = "❌"
    generate_ms = (time.time() - t_gen_start) * 1000

    # ── Score ────────────────────────────────────────────────────────────────
    scores = score_answer(answer, profile["condition_label"], rag_context)

    # ── Store ────────────────────────────────────────────────────────────────
    record = {
        "model":          args.label,
        "ollama_tag":     args.model,
        "evaluated_at":   datetime.now().isoformat(),
        **profile,
        "rag_hits":       len(hits),
        "rag_context":    rag_context,
        "generated_answer": answer,
        "answer_length":  len(answer),
        "retrieve_ms":    round(retrieve_ms, 1),
        "generate_ms":    round(generate_ms, 1),
        "total_ms":       round(retrieve_ms + generate_ms, 1),
        **scores,
    }
    results.append(record)

    # Crash-safe: write after every profile
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    total_ms = retrieve_ms + generate_ms
    print(
        f"{status}  CoT={scores['cot_score']:.2f}  "
        f"XAI={scores['xai_score']:.2f}  "
        f"RAF={scores['raf_score']:.2f}  "
        f"({total_ms:,.0f} ms)"
    )

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
n = len(results)
if n > 0:
    avg_cot = round(sum(r["cot_score"]  for r in results) / n, 3)
    avg_xai = round(sum(r["xai_score"]  for r in results) / n, 3)
    avg_raf = round(sum(r["raf_score"]  for r in results) / n, 3)
    avg_ms  = round(sum(r["total_ms"]   for r in results) / n, 1)
    xai_pct = round(sum(1 for r in results if r["xai_block_found"]) / n * 100, 1)
    cot_nz  = sum(1 for r in results if r["cot_score"] > 0)

    summary = {
        "model":       args.label,
        "ollama_tag":  args.model,
        "n":           n,
        "avg_cot":     avg_cot,
        "avg_xai":     avg_xai,
        "avg_raf":     avg_raf,
        "avg_ms":      avg_ms,
        "xai_block_pct": xai_pct,
        "cot_nonzero": cot_nz,
        "num_ctx":     args.num_ctx,
        "num_predict": args.num_predict,
        "top_k":       args.top_k,
        "completed_at": datetime.now().isoformat(),
    }
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*68}")
    print(f"  ✅  {args.label} done  —  {n} records")
    print(f"  CoT: {avg_cot:.3f}  XAI: {avg_xai:.3f}  RAF: {avg_raf:.3f}")
    print(f"  XAI block: {xai_pct}%    CoT>0: {cot_nz}/{n}")
    print(f"  Avg latency: {avg_ms:,.0f} ms")
    print(f"  Results  →  {output_file}")
    print(f"  Summary  →  {summary_file}")
    print(f"{'='*68}")
