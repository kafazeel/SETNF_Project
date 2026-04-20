# SETNF — SLM Head-to-Head Comparison Guide
## Phi-3.5-mini · Phi-4-mini · Qwen2.5-3B · Llama-3.2-3B
### RAG + Qdrant + BAAI/bge-m3 · Research Paper Pipeline

**Hardware:** AMD Ryzen 7 260 | RTX 5050 8GB VRAM | CUDA 13.0 | 24 GB RAM | Python 3.12 (conda: setnf)

---

## Experiment Design Overview

| Dimension | Detail |
|---|---|
| **Models** | Phi-3.5-mini-instruct · Phi-4-mini-instruct · Qwen2.5-3B-Instruct · Llama-3.2-3B-Instruct |
| **Modes** | Zero-Shot · RAG Only · RAG+Reranker |
| **Total runs** | 4 models × 3 modes × 50 queries = **600 records** |
| **Embedding** | BAAI/bge-m3 (dense, 1024-dim) on RTX 5050 |
| **Reranker** | BAAI/bge-reranker-v2-m3 |
| **Vector DB** | Qdrant (Docker) — cosine similarity, HNSW index |
| **Corpus** | Kerala/South-Indian nutrition documents (PDF, TXT, CSV) |
| **Query set** | 50 expert queries across 8 categories |
| **Evaluation** | ROUGE-1/2/L, BLEU, Faithfulness, Answer Relevancy, Numeric Accuracy, Latency |

---

## PHASE 0 — Project Structure

Create the following directory tree in your `setnf/` project root:

```
setnf/
├── config.py                        ← Global settings (Pydantic)
├── .env                             ← Optional env overrides
├── requirements.txt                 ← All dependencies
│
├── data/
│   └── corpus/                      ← YOUR nutrition documents go here
│       ├── indb/                    ← Indian Nutritional Database files
│       ├── usda/                    ← USDA data files
│       └── kerala/                  ← Kerala-specific recipes/nutrition
│
├── experiments/
│   ├── ingest.py                    ← Phase 1: Embed + upload to Qdrant
│   ├── queries.json                 ← 50 evaluation queries
│   ├── evaluator.py                 ← Phase 3: 600-record evaluation
│   ├── analyse.py                   ← Phase 4: Statistical analysis
│   ├── visualise.py                 ← Phase 4: Paper figures (300 DPI)
│   └── results/                     ← Auto-created: JSON results + tables + charts
│
└── app/
    ├── __init__.py
    ├── main.py                      ← FastAPI entry point
    ├── models/
    │   ├── __init__.py
    │   └── schemas.py               ← Pydantic request/response models
    ├── services/
    │   ├── __init__.py
    │   └── rag_service.py           ← Singleton RAG service
    └── api/
        ├── __init__.py
        └── routes/
            ├── __init__.py
            ├── health.py            ← GET /health
            ├── meal_plan.py         ← POST /api/v1/meal-plan
            └── comparison.py        ← POST /api/v1/compare, /benchmark, GET /models/status
```

Run this once to create all directories:

```bash
conda activate setnf
cd setnf

mkdir -p data/corpus/indb data/corpus/usda data/corpus/kerala
mkdir -p experiments/results
mkdir -p app/models app/services app/api/routes
touch app/__init__.py app/models/__init__.py app/services/__init__.py
touch app/api/__init__.py app/api/routes/__init__.py
```

---

## PHASE 1 — Install All Dependencies

### Step 1.1 — Create requirements.txt

Save as `requirements.txt` in your project root:

```txt
# ── Core ─────────────────────────────────────────────────────
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
pydantic>=2.7.0
pydantic-settings>=2.3.0

# ── LLM / Inference ──────────────────────────────────────────
ollama>=0.3.0

# ── Embeddings / Reranker ─────────────────────────────────────
FlagEmbedding>=1.3.0
torch>=2.7.0          # Must be CUDA 13.0 compatible (RTX 5050)

# ── Vector Store ─────────────────────────────────────────────
qdrant-client>=1.11.0

# ── Document Loading ─────────────────────────────────────────
langchain>=0.3.0
langchain-community>=0.3.0
langchain-text-splitters>=0.3.0
pypdf>=4.0.0
unstructured>=0.14.0

# ── Evaluation Metrics ───────────────────────────────────────
rouge-score>=0.1.2
nltk>=3.9.0
scipy>=1.13.0
numpy>=1.26.0
pandas>=2.2.0

# ── Visualisation ────────────────────────────────────────────
matplotlib>=3.9.0

# ── Utilities ────────────────────────────────────────────────
loguru>=0.7.2
tqdm>=4.66.0
python-dotenv>=1.0.0
```

### Step 1.2 — Install dependencies

```bash
conda activate setnf

# Install PyTorch 2.7 with CUDA 13.0 for RTX 5050 FIRST
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# Verify GPU detection
python -c "import torch; print(torch.cuda.get_device_name(0))"
# Expected: NVIDIA GeForce RTX 5050 Laptop GPU

# Install remaining packages
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

---

## PHASE 2 — Pull All 4 Ollama Models

### Step 2.1 — Pull models one by one

Open a new terminal (keep it running alongside your work):

```bash
# Model 1: Phi-3.5-mini-instruct (~2.2 GB)
ollama pull phi3.5

# Model 2: Phi-4-mini-instruct (~2.3 GB)
ollama pull phi4-mini

# Model 3: Qwen2.5-3B-Instruct (~1.9 GB)
ollama pull qwen2.5:3b

# Model 4: Llama-3.2-3B-Instruct (~2.0 GB)
ollama pull llama3.2:3b
```

### Step 2.2 — Verify all models are available

```bash
ollama list
```

Expected output:
```
NAME                    ID              SIZE    MODIFIED
phi3.5:latest           abc123...       2.2 GB  X minutes ago
phi4-mini:latest        def456...       2.3 GB  X minutes ago
qwen2.5:3b             ghi789...       1.9 GB  X minutes ago
llama3.2:3b            jkl012...       2.0 GB  X minutes ago
```

### Step 2.3 — Quick sanity test each model

```bash
ollama run phi3.5 "What is the protein content of red rice per 100g? Answer in one line."
ollama run phi4-mini "What is the protein content of red rice per 100g? Answer in one line."
ollama run qwen2.5:3b "What is the protein content of red rice per 100g? Answer in one line."
ollama run llama3.2:3b "What is the protein content of red rice per 100g? Answer in one line."
```

> **Note:** Only ONE model loads into GPU VRAM at a time. Ollama auto-swaps. This is intentional and correct for your 8GB RTX 5050.

---

## PHASE 3 — Start Qdrant Vector Store

### Step 3.1 — Start Qdrant with Docker

```bash
docker pull qdrant/qdrant

docker run -d \
  --name setnf_qdrant \
  -p 6333:6333 \
  -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant
```

### Step 3.2 — Verify Qdrant is running

```bash
# Should return {"title":"qdrant","version":"..."}
curl http://localhost:6333/
```

Or open http://localhost:6333/dashboard in your browser.

---

## PHASE 4 — Copy All Code Files

Save each file to the correct path as shown. All 14 source files are provided in the downloadable archive. Quick save sequence:

```bash
# Place files at these exact paths:
setnf/config.py
setnf/experiments/ingest.py
setnf/experiments/queries.json
setnf/experiments/evaluator.py
setnf/experiments/analyse.py
setnf/experiments/visualise.py
setnf/app/main.py
setnf/app/models/schemas.py
setnf/app/services/rag_service.py
setnf/app/api/routes/health.py
setnf/app/api/routes/meal_plan.py
setnf/app/api/routes/comparison.py
```

---

## PHASE 5 — Prepare Nutrition Corpus

### Step 5.1 — Recommended data sources

Add your nutrition documents to `data/corpus/`:

| Subfolder | Source | Format |
|---|---|---|
| `data/corpus/indb/` | ICMR Indian Nutritional Database | PDF / CSV |
| `data/corpus/usda/` | USDA FoodData Central exports | CSV |
| `data/corpus/kerala/` | Kerala-specific recipe / nutrition articles | TXT / PDF |

**Minimum viable corpus:** Even without external files, `ingest.py` auto-creates a sample corpus with 10 Kerala nutrition paragraphs to let you test the pipeline immediately.

### Step 5.2 — Run corpus ingestion

```bash
conda activate setnf
cd setnf
python experiments/ingest.py
```

**Expected output:**

```
INFO  | Loading BAAI/bge-m3 on cuda...
INFO  | GPU: NVIDIA GeForce RTX 5050 Laptop GPU | VRAM: 8.0 GB
SUCCESS | BGE-M3 loaded.
SUCCESS | Collection 'setnf_nutrition_v1' created (dim=1024, COSINE).
INFO  | sample_nutrition.txt: 10 chunks
SUCCESS | Total chunks to embed: 10
Embedding & Uploading: 100%|████████████| 1/1 [00:08<00:00,  8.2s/it]
SUCCESS | Ingestion complete! Vectors stored: 10
```

### Step 5.3 — Verify collection in Qdrant

```bash
curl "http://localhost:6333/collections/setnf_nutrition_v1"
```

---

## PHASE 6 — Run the Full Evaluation (600 Records)

### Step 6.1 — Verify the query set exists

```bash
python -c "
import json
with open('experiments/queries.json') as f:
    qs = json.load(f)
print(f'Queries loaded: {len(qs)}')
cats = set(q['category'] for q in qs)
print(f'Categories: {cats}')
"
```

### Step 6.2 — Start the evaluation

> ⚠️ This takes approximately **3–5 hours** on your hardware. Runs unattended.

```bash
conda activate setnf
cd setnf
python experiments/evaluator.py
```

**Progress display:**

```
INFO  | SETNF — SLM Comparison Evaluation
INFO  | Models: ['Phi-3.5-mini-instruct', 'Phi-4-mini-instruct', 'Qwen2.5-3B-Instruct', 'Llama-3.2-3B-Instruct']
====== Model: Phi-3.5-mini-instruct (phi3.5) ======
  Warm-up OK: phi3.5
  Running: Mode 1: Zero-Shot
  Phi-3.5 / zero_shot: 100%|████████| 50/50 [08:22<00:00, 10.0s/it]
  Running: Mode 2: RAG Only
  Phi-3.5 / rag:       100%|████████| 50/50 [09:45<00:00, 11.7s/it]
  Running: Mode 3: RAG+Reranker
  Phi-3.5 / rag_rerank: 100%|████████| 50/50 [10:12<00:00, 12.2s/it]
... (repeats for all 4 models)
SUCCESS | Evaluation complete! 600 records → experiments/results/raw_results_20260409_143022.json
```

### Step 6.3 — Resume if interrupted

The evaluator saves incrementally. If interrupted, check the partial JSON file. Re-run and it will overwrite. For partial re-runs, filter by model:

```python
# In evaluator.py, temporarily set:
settings.MODELS = settings.MODELS[2:]  # Skip first 2 completed models
```

---

## PHASE 7 — Statistical Analysis

```bash
conda activate setnf
cd setnf
python experiments/analyse.py
```

**Output files in `experiments/results/tables/`:**

| File | Content |
|---|---|
| `table1_model_specs.csv` | Model parameters, context length, VRAM |
| `table2_main_results.csv` | Mean ± Std for all metrics × all conditions |
| `table3_rag_improvement.csv` | Delta scores: RAG+Reranker vs Zero-Shot |
| `table4_category_analysis.csv` | Per-category ROUGE-1 and Faithfulness |
| `table5_significance.csv` | Wilcoxon signed-rank test results |
| `table6_latency.csv` | Latency distribution statistics |

---

## PHASE 8 — Generate Paper Figures

```bash
conda activate setnf
cd setnf
python experiments/visualise.py
```

**Output files in `experiments/results/charts/` (300 DPI PNG):**

| Figure | Content |
|---|---|
| `fig1_rougeL_comparison.png` | Grouped bar chart: ROUGE-L across 3 modes |
| `fig2_radar_rag_reranker.png` | Radar chart: 6 metrics in RAG+Reranker mode |
| `fig3_mode_ablation.png` | Line plot: ROUGE-L and Faithfulness across modes |
| `fig4_latency_boxplot.png` | Box plot: Latency distribution per model |
| `fig5_category_heatmap.png` | Heatmap: ROUGE-1 by model × query category |

---

## PHASE 9 — Start FastAPI Server

### Step 9.1 — Launch the API

```bash
conda activate setnf
cd setnf
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Expected startup:**

```
INFO  | Starting SETNF v1.0.0
INFO  | GPU: NVIDIA GeForce RTX 5050 Laptop GPU
INFO  | VRAM: 8.0 GB
INFO  | Loading BAAI/bge-m3 on cuda...
SUCCESS | BGE-M3 loaded.
SUCCESS | BGE Reranker loaded.
SUCCESS | SETNF API ready.
INFO  | Uvicorn running on http://0.0.0.0:8000
```

### Step 9.2 — Test all endpoints

Open Swagger UI: **http://localhost:8000/docs**

**Quick test via curl:**

```bash
# Health check
curl http://localhost:8000/health

# Compare all 4 models on one query
curl -X POST http://localhost:8000/api/v1/compare \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the protein content of 100g of kadala (black chickpeas)?",
    "mode": "rag_reranker",
    "models": ["phi3.5", "phi4-mini", "qwen2.5:3b", "llama3.2:3b"]
  }'

# Generate meal plan
curl -X POST http://localhost:8000/api/v1/meal-plan \
  -H "Content-Type: application/json" \
  -d '{
    "user_profile": {
      "age": 35, "weight_kg": 70, "height_cm": 170,
      "gender": "male", "activity_level": "moderate",
      "health_conditions": ["diabetes"], "dietary_preference": "non_vegetarian"
    },
    "model": "phi4-mini",
    "mode": "rag_reranker"
  }'

# Mini benchmark (5 queries × 4 models × 3 modes)
curl -X POST http://localhost:8000/api/v1/benchmark \
  -H "Content-Type: application/json" \
  -d '{
    "queries": [
      "Protein in 100g red rice?",
      "GI of ragi vs tapioca?",
      "Iron content of drumstick leaves?",
      "Calories in Nendran banana?",
      "Calcium in ragi per 100g?"
    ],
    "models": ["phi3.5", "phi4-mini", "qwen2.5:3b", "llama3.2:3b"],
    "modes": ["zero_shot", "rag", "rag_reranker"]
  }'
```

---

## PHASE 10 — FastAPI Endpoints Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API root and model list |
| `/health` | GET | System health (Ollama, Qdrant, GPU) |
| `/docs` | GET | Interactive Swagger UI |
| `/api/v1/meal-plan` | POST | Single-model meal plan generation |
| `/api/v1/compare` | POST | Side-by-side response from all 4 models |
| `/api/v1/benchmark` | POST | Mini benchmark with ROUGE/BLEU metrics |
| `/api/v1/models/status` | GET | Which models are pulled and ready |

---

## Experiment Execution Timeline

| Phase | Task | Duration |
|---|---|---|
| Phase 0–2 | Setup + model pulls | ~30 min |
| Phase 3 | Qdrant + corpus ingest | ~10 min |
| Phase 4 | Copy code files | ~5 min |
| Phase 5 | Full evaluation (600 runs) | ~3–5 hours |
| Phase 6 | Analysis + figures | ~5 min |
| Phase 7 | FastAPI server | Ongoing |

---

## Paper Metrics Reporting Guide

For your research paper, report these in Table 2 (primary results):

| Metric | Abbreviation | Higher = Better | Notes |
|---|---|---|---|
| ROUGE-1 F1 | R-1 | ✓ | Unigram overlap |
| ROUGE-2 F1 | R-2 | ✓ | Bigram overlap |
| ROUGE-L F1 | R-L | ✓ | Longest common subsequence |
| BLEU | BLEU | ✓ | n-gram precision with brevity penalty |
| Faithfulness | Faith. | ✓ | Keyword coverage of reference |
| Numeric Accuracy | NA | ✓ | Numerical value matching |
| Latency (s) | Lat. | ✗ | Lower = better for usability |

Report mean ± standard deviation. Use Wilcoxon signed-rank test (Table 5) to establish statistical significance (p < 0.05) for claims about mode superiority.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `CUDA error: no kernel image` | PyTorch CUDA version mismatch. Run `pip install torch --index-url https://download.pytorch.org/whl/cu130` |
| `ollama: model not found` | Run `ollama pull llama3.2:3b` (note: no space) |
| Qdrant connection refused | Run `docker start setnf_qdrant` |
| BGE-M3 OOM on GPU | Reduce `BATCH_SIZE` in config.py from 16 to 8 |
| Slow generation (>30s/response) | Normal. RTX 5050 processes ~20-25 tokens/sec for 3B models |
| `NLTK punkt not found` | Run `python -c "import nltk; nltk.download('punkt_tab')"` |
| `FlagEmbedding not found` | Run `pip install FlagEmbedding` (case-sensitive!) |
