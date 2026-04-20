"""
SETNF Phase 4 — Paper Figures (300 DPI, journal-quality)
Generates 5 figures for the research paper.

Usage:
    python experiments/visualise.py
"""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import settings

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          10,
    "axes.titlesize":     11,
    "axes.labelsize":     10,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})

CHARTS_DIR  = f"{settings.RESULTS_DIR}/charts"
Path(CHARTS_DIR).mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "Phi-3.5-mini-instruct": "Phi-3.5",
    "Phi-4-mini-instruct":   "Phi-4-mini",
    "Qwen2.5-3B-Instruct":   "Qwen2.5-3B",
    "Llama-3.2-3B-Instruct": "Llama-3.2",
}
COLORS = {
    "Phi-3.5-mini-instruct": "#1565C0",
    "Phi-4-mini-instruct":   "#2E7D32",
    "Qwen2.5-3B-Instruct":   "#E65100",
    "Llama-3.2-3B-Instruct": "#6A1B9A",
}
MODES       = ["zero_shot", "rag", "rag_reranker"]
MODE_LABELS = ["Zero-Shot", "RAG Only", "RAG+Reranker"]
MODEL_ORDER = list(MODEL_NAMES.keys())


def load_data() -> pd.DataFrame:
    files = sorted(glob.glob(f"{settings.RESULTS_DIR}/raw_results_*.json"))
    if not files:
        raise FileNotFoundError("No result files found. Run evaluator.py first.")
    with open(files[-1]) as f:
        return pd.DataFrame(json.load(f))


# ── Figure 1: Grouped Bar — ROUGE-L across Models × Modes ────────
def fig1_rougeL_grouped(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, mode, label in zip(axes, MODES, MODE_LABELS):
        sub   = df[df["mode"] == mode]
        means = [sub[sub["model_name"]==m]["rougeL_f"].mean() for m in MODEL_ORDER]
        stds  = [sub[sub["model_name"]==m]["rougeL_f"].std()  for m in MODEL_ORDER]
        xs    = range(len(MODEL_ORDER))
        bars  = ax.bar(xs, means, yerr=stds, color=[COLORS[m] for m in MODEL_ORDER],
                       capsize=4, width=0.6, edgecolor="white", linewidth=0.8, alpha=0.85)
        ax.set_title(label, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([MODEL_NAMES[m] for m in MODEL_ORDER], rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        if ax == axes[0]:
            ax.set_ylabel("ROUGE-L F1 Score")
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Figure 1: ROUGE-L Comparison Across SLMs and Operational Modes",
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    path = f"{CHARTS_DIR}/fig1_rougeL_comparison.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 2: Radar — Multi-Metric (RAG+Reranker) ────────────────
def fig2_radar(df: pd.DataFrame):
    sub      = df[df["mode"] == "rag_reranker"]
    met_cols = ["rouge1_f","rouge2_f","rougeL_f","bleu","faithfulness","answer_relevancy"]
    met_labs = ["ROUGE-1","ROUGE-2","ROUGE-L","BLEU","Faithfulness","Answer
Relevancy"]
    N        = len(met_cols)
    angles   = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for model in MODEL_ORDER:
        vals = sub[sub["model_name"]==model][met_cols].mean().values.tolist() +                [sub[sub["model_name"]==model][met_cols[0]].mean()]
        ax.plot(angles, vals, "o-", lw=2, color=COLORS[model], label=MODEL_NAMES[model])
        ax.fill(angles, vals, alpha=0.07, color=COLORS[model])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(met_labs, size=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], size=7)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.15))
    ax.set_title("Figure 2: Multi-Metric Profile — RAG+Reranker Mode",
                 fontweight="bold", pad=20)
    plt.tight_layout()
    path = f"{CHARTS_DIR}/fig2_radar_rag_reranker.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 3: Mode Ablation — Line Plot per Model ─────────────────
def fig3_mode_ablation(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, ylabel in zip(axes, ["rougeL_f","faithfulness"], ["ROUGE-L","Faithfulness"]):
        for model in MODEL_ORDER:
            vals = []
            for mode in MODES:
                sub = df[(df["model_name"]==model) & (df["mode"]==mode)]
                vals.append(sub[metric].mean() if not sub.empty else 0)
            ax.plot([1,2,3], vals, "o-", color=COLORS[model],
                    label=MODEL_NAMES[model], lw=2, markersize=7)
            for x, v in zip([1,2,3], vals):
                ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=7,
                            color=COLORS[model])

        ax.set_xticks([1,2,3])
        ax.set_xticklabels(MODE_LABELS)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.set_title(f"{ylabel} Across Modes", fontweight="bold")

    fig.suptitle("Figure 3: Mode Ablation Study — Impact of RAG Pipeline Components",
                 fontweight="bold")
    plt.tight_layout()
    path = f"{CHARTS_DIR}/fig3_mode_ablation.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 4: Latency Box Plot ────────────────────────────────────
def fig4_latency(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    for ax, mode, label in zip(axes, MODES, MODE_LABELS):
        data = [df[(df["model_name"]==m) & (df["mode"]==mode)]["latency_s"].dropna().values
                for m in MODEL_ORDER]
        bp = ax.boxplot(data, patch_artist=True, notch=False,
                        medianprops={"color":"white","linewidth":2})
        for patch, model in zip(bp["boxes"], MODEL_ORDER):
            patch.set_facecolor(COLORS[model])
            patch.set_alpha(0.8)
        ax.set_xticklabels([MODEL_NAMES[m] for m in MODEL_ORDER], rotation=25, ha="right")
        ax.set_title(label, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        if ax == axes[0]:
            ax.set_ylabel("Response Latency (seconds)")

    fig.suptitle("Figure 4: Response Latency Distribution Across Models and Modes",
                 fontweight="bold")
    plt.tight_layout()
    path = f"{CHARTS_DIR}/fig4_latency_boxplot.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 5: Category Heatmap ────────────────────────────────────
def fig5_category_heatmap(df: pd.DataFrame):
    rr_df = df[df["mode"] == "rag_reranker"]
    cats  = sorted(rr_df["category"].unique())
    data  = []
    for model in MODEL_ORDER:
        row = []
        for cat in cats:
            sub = rr_df[(rr_df["model_name"]==model) & (rr_df["category"]==cat)]
            row.append(sub["rouge1_f"].mean() if not sub.empty else 0)
        data.append(row)

    matrix = np.array(data)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c.replace("_"," ").title() for c in cats], rotation=30, ha="right")
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([MODEL_NAMES[m] for m in MODEL_ORDER])
    for i in range(len(MODEL_ORDER)):
        for j in range(len(cats)):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    color="black" if matrix[i,j] < 0.6 else "white", fontsize=8)
    plt.colorbar(im, ax=ax, label="ROUGE-1 F1")
    ax.set_title("Figure 5: ROUGE-1 Heatmap by Model and Query Category (RAG+Reranker)",
                 fontweight="bold")
    plt.tight_layout()
    path = f"{CHARTS_DIR}/fig5_category_heatmap.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    print("SETNF — Generating Paper Figures")
    df = load_data()
    fig1_rougeL_grouped(df)
    fig2_radar(df)
    fig3_mode_ablation(df)
    fig4_latency(df)
    fig5_category_heatmap(df)
    print(f"\nAll 5 figures saved to: {CHARTS_DIR}")
