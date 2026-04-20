"""
SETNF Phase 4 — Statistical Analysis
Generates all tables for the research paper.

Usage:
    python experiments/analyse.py
"""
import sys, json, glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import settings

import pandas as pd
import numpy as np
from scipy import stats
from loguru import logger

RESULTS_DIR = settings.RESULTS_DIR
TABLES_DIR  = f"{RESULTS_DIR}/tables"
Path(TABLES_DIR).mkdir(parents=True, exist_ok=True)

METRICS = ["rouge1_f", "rouge2_f", "rougeL_f", "bleu",
           "faithfulness", "answer_relevancy", "numeric_accuracy", "latency_s"]

METRIC_NAMES = {
    "rouge1_f":         "ROUGE-1",
    "rouge2_f":         "ROUGE-2",
    "rougeL_f":         "ROUGE-L",
    "bleu":             "BLEU",
    "faithfulness":     "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "numeric_accuracy": "Numeric Accuracy",
    "latency_s":        "Latency (s)",
}

MODEL_ORDER = ["Phi-3.5-mini-instruct","Phi-4-mini-instruct",
               "Qwen2.5-3B-Instruct","Llama-3.2-3B-Instruct"]
MODE_ORDER  = ["zero_shot", "rag", "rag_reranker"]
MODE_LABELS = {"zero_shot":"Zero-Shot","rag":"RAG Only","rag_reranker":"RAG+Reranker"}


def load_latest() -> pd.DataFrame:
    files = sorted(glob.glob(f"{RESULTS_DIR}/raw_results_*.json"))
    if not files:
        raise FileNotFoundError(f"No result files in {RESULTS_DIR}. Run evaluator.py first.")
    latest = files[-1]
    logger.info(f"Loading: {latest}")
    with open(latest) as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    logger.info(f"Records: {len(df)} | Models: {df['model_name'].nunique()} | Modes: {df['mode'].nunique()}")
    return df


def table1_model_specs() -> pd.DataFrame:
    """Table 1: Model Specifications"""
    rows = [
        ["Phi-3.5-mini-instruct",  "3.8B", "Microsoft", "128K", "~2.2 GB", "phi3.5"],
        ["Phi-4-mini-instruct",    "3.8B", "Microsoft", "128K", "~2.3 GB", "phi4-mini"],
        ["Qwen2.5-3B-Instruct",    "3.0B", "Alibaba",   "128K", "~1.9 GB", "qwen2.5:3b"],
        ["Llama-3.2-3B-Instruct",  "3.0B", "Meta",      "128K", "~2.0 GB", "llama3.2:3b"],
    ]
    df = pd.DataFrame(rows, columns=["Model","Parameters","Developer","Context","VRAM (Q4)","Ollama Tag"])
    df.to_csv(f"{TABLES_DIR}/table1_model_specs.csv", index=False)
    logger.info("Table 1 saved: model specs")
    return df


def table2_main_results(df: pd.DataFrame) -> pd.DataFrame:
    """Table 2: Main Results — Mean ± Std per Model × Mode"""
    rows = []
    for model in MODEL_ORDER:
        for mode in MODE_ORDER:
            sub = df[(df["model_name"]==model) & (df["mode"]==mode)]
            if sub.empty:
                continue
            row = {"Model": model, "Mode": MODE_LABELS[mode]}
            for m in METRICS:
                row[METRIC_NAMES[m]] = f"{sub[m].mean():.4f} ± {sub[m].std():.4f}"
            rows.append(row)
    t2 = pd.DataFrame(rows)
    t2.to_csv(f"{TABLES_DIR}/table2_main_results.csv", index=False)
    logger.info("Table 2 saved: main results")
    print("\n=== TABLE 2: Main Results ===")
    print(t2.to_string(index=False))
    return t2


def table3_rag_improvement(df: pd.DataFrame) -> pd.DataFrame:
    """Table 3: RAG Improvement over Zero-Shot (delta)"""
    rows = []
    for model in MODEL_ORDER:
        mdf = df[df["model_name"] == model]
        zs  = mdf[mdf["mode"] == "zero_shot"]
        rr  = mdf[mdf["mode"] == "rag_reranker"]
        if zs.empty or rr.empty:
            continue
        row = {"Model": model}
        for m in ["rouge1_f","rougeL_f","faithfulness","latency_s"]:
            delta = rr[m].mean() - zs[m].mean()
            row[f"Δ {METRIC_NAMES[m]}"] = f"{delta:+.4f}"
        rows.append(row)
    t3 = pd.DataFrame(rows)
    t3.to_csv(f"{TABLES_DIR}/table3_rag_improvement.csv", index=False)
    logger.info("Table 3 saved: RAG improvement")
    print("\n=== TABLE 3: RAG+Reranker vs Zero-Shot Improvement ===")
    print(t3.to_string(index=False))
    return t3


def table4_category_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Table 4: Per-Category Performance (RAG+Reranker mode)"""
    rr_df = df[df["mode"] == "rag_reranker"]
    t4    = rr_df.groupby(["model_name","category"])[["rouge1_f","faithfulness","latency_s"]].mean().round(4)
    t4.to_csv(f"{TABLES_DIR}/table4_category_analysis.csv")
    logger.info("Table 4 saved: category analysis")
    return t4


def table5_statistical_significance(df: pd.DataFrame) -> pd.DataFrame:
    """Table 5: Wilcoxon Signed-Rank Test (Zero-Shot vs RAG+Reranker)"""
    rows = []
    for model in MODEL_ORDER:
        mdf    = df[df["model_name"] == model]
        zs_r1  = mdf[mdf["mode"]=="zero_shot"]["rouge1_f"].values
        rr_r1  = mdf[mdf["mode"]=="rag_reranker"]["rouge1_f"].values
        n      = min(len(zs_r1), len(rr_r1))
        if n < 5:
            continue
        stat, p = stats.wilcoxon(zs_r1[:n], rr_r1[:n])
        sig      = "Yes *" if p < 0.05 else "No"
        sig      = "Yes **" if p < 0.01 else sig
        rows.append({
            "Model":   model,
            "W-stat":  round(stat, 2),
            "p-value": round(p, 4),
            "Significant (α=0.05)": sig,
            "Effect": "RAG improves" if rr_r1.mean() > zs_r1.mean() else "No improvement"
        })
    t5 = pd.DataFrame(rows)
    t5.to_csv(f"{TABLES_DIR}/table5_significance.csv", index=False)
    logger.info("Table 5 saved: statistical significance")
    print("\n=== TABLE 5: Statistical Significance ===")
    print(t5.to_string(index=False))
    return t5


def table6_latency_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """Table 6: Latency and GPU Efficiency"""
    t6 = df.groupby(["model_name","mode"])[["latency_s","gpu_memory_mb"]].agg(
        ["mean","std","min","max"]
    ).round(3)
    t6.to_csv(f"{TABLES_DIR}/table6_latency.csv")
    logger.info("Table 6 saved: latency and efficiency")
    return t6


if __name__ == "__main__":
    logger.info("SETNF — Statistical Analysis")
    df = load_latest()

    table1_model_specs()
    table2_main_results(df)
    table3_rag_improvement(df)
    table4_category_analysis(df)
    table5_statistical_significance(df)
    table6_latency_efficiency(df)

    logger.success(f"All tables saved to: {TABLES_DIR}")
