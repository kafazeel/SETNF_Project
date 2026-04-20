# SETNF — SLM-Enhanced Transparent Nutrition Framework
> PhD Research Project | Version 1.0.0

## Project Structure
SETNF_Project/
├── experiments/
│ ├── ingest.py # Data ingestion → Qdrant (29,670 vectors)
│ ├── run_evaluation_final.py # Baseline 5-patient evaluation
│ ├── results_baseline/ # Baseline results (4 models × 5 patients)
│ └── phase1/ # Phase 1 RAF improvement scripts (S1-S3-S5)
│ ├── step1_fix_metadata.py # S3: Fix food_name in Qdrant
│ ├── step2_verify_metadata.py # S3: Verify fix
│ ├── step3_reranker.py # S1: Clinical re-ranker module
│ └── step4_evaluate_phase1.py # Full 50-patient Phase 1 evaluation
├── data/
│ └── preprocessed/ # ifct2017_chunks.json, indb_chunks.json, etc.
├── docs/ # Paper drafts, notes
└── README.md

## Environment
- Python 3.12, Conda env: setnf
- GPU: NVIDIA RTX 5050 (8GB VRAM), CUDA 13.0
- Qdrant: localhost:6333, Collection: setnf_nutrition
- Embedding: BAAI/bge-large-en-v1.5
- SLMs via Ollama: phi-3.5-mini, phi-4-mini, qwen2.5:3b, llama-3.2:3b

## Baseline Results (v1.0)
| Model        | CoT  | XAI  | RAF  | Latency |
|--------------|------|------|------|---------|
| Qwen2.5-3B   | 1.00 | 0.84 | 0.22 | 17,338ms|
| Phi-4-mini   | 1.00 | 0.88 | 0.18 | 20,298ms|
| Phi-3.5-mini | 0.80 | 0.96 | 0.14 | 18,796ms|
| Llama-3.2-3B | 0.20 | 0.28 | 0.03 | 4,088ms |

## Version History
- v1.0.0 — Baseline evaluation complete (4 models, 5 patients, 3 datasets ingested)
