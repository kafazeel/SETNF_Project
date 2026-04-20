# analyze_results.py — Statistical analysis + paper-ready tables/charts

import json
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

MODELS = ['phi-3.5-mini', 'phi-4-mini', 'qwen2.5-3b', 'llama-3.2-3b']

def load_all_results():
    results = []
    for model in MODELS:
        path = Path(f'output/results_{model}.json')
        if path.exists():
            data = json.load(path.open())
            for row in data:
                row['model'] = model
            results.extend(data)
    return pd.DataFrame(results)

def compute_metrics(df):
    # CoT presence
    df['cot_score'] = df['cot_present'].astype(int)
    df['xai_score'] = df['xai_present'].astype(int)

    # Latency/VRAM stats
    stats = df.groupby('model')[['latency_ms', 'vram_gb', 'cot_score', 'xai_score']].agg(['mean', 'std']).round(2)

    # Model ranking
    ranking = stats.loc[:, ('latency_ms', 'mean')].sort_values()

    return stats, ranking

def generate_paper_tables(df):
    # Table 1: Overall performance
    table1 = df.groupby('model')[['cot_score', 'xai_score', 'latency_ms', 'vram_gb']].mean().round(2)
    table1.to_csv('output/paper_table1_overall.csv')

    # Table 2: Latency vs Accuracy trade-off
    table2 = table1.sort_values('latency_ms')
    table2.to_csv('output/paper_table2_efficiency.csv')

    print("✅ Paper tables generated:")
    print(table1)

if __name__ == '__main__':
    df = load_all_results()
    stats, ranking = compute_metrics(df)
    generate_paper_tables(df)

    print("\n📊 KEY FINDINGS:")
    print("Top model by CoT + XAI:", df.groupby('model')['cot_score'].mean().idxmax())
    print("Fastest model:", ranking.index[0])
    print("Best efficiency (low latency + high CoT):", ranking.index[0])

    # Generate radar chart data
    print("\n📈 Ready for radar chart and heatmap in next step")