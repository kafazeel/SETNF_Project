"""
SETNF Global Configuration
Hardware: RTX 5050 8GB | CUDA 13.0 | Driver 581.31 | Python 3.12
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List

class Settings(BaseSettings):
    # ── App ─────────────────────────────────────────────────
    APP_NAME:    str = "SETNF"
    APP_VERSION: str = "1.0.0"
    DEBUG:       bool = True
    HOST:        str = "0.0.0.0"
    PORT:        int = 8000

    # ── SLM Models (4 models being compared) ────────────────
    MODELS: List[dict] = [
        {"key": "phi3_5",    "name": "Phi-3.5-mini-instruct",  "ollama": "phi3.5",       "params": "3.8B"},
        {"key": "phi4_mini", "name": "Phi-4-mini-instruct",    "ollama": "phi4-mini",    "params": "3.8B"},
        {"key": "qwen2_5",   "name": "Qwen2.5-3B-Instruct",    "ollama": "qwen2.5:3b",   "params": "3B"},
        {"key": "llama3_2",  "name": "Llama-3.2-3B-Instruct",  "ollama": "llama3.2:3b",  "params": "3B"},
    ]

    # ── Ollama ───────────────────────────────────────────────
    OLLAMA_BASE_URL:   str   = "http://localhost:11434"
    OLLAMA_TIMEOUT:    int   = 120
    TEMPERATURE:       float = 0.1
    MAX_TOKENS:        int   = 512
    TOP_P:             float = 0.9

    # ── Qdrant ───────────────────────────────────────────────
    QDRANT_HOST:       str = "localhost"
    QDRANT_PORT:       int = 6333
    QDRANT_COLLECTION: str = "setnf_nutrition_v1"

    # ── BGE-M3 Embedding ─────────────────────────────────────
    EMBED_MODEL:    str = "BAAI/bge-m3"
    EMBED_DIM:      int = 1024         # BGE-M3 dense vector dimension
    EMBED_DEVICE:   str = "cuda"       # RTX 5050 8GB handles this
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

    # ── RAG Settings ─────────────────────────────────────────
    TOP_K:              int   = 5
    TOP_K_RERANK:       int   = 10
    CHUNK_SIZE:         int   = 512
    CHUNK_OVERLAP:      int   = 64
    SIMILARITY_THRESHOLD: float = 0.70
    BATCH_SIZE:         int   = 16

    # ── Evaluation ───────────────────────────────────────────
    EVAL_QUERIES_PATH: str = "experiments/queries.json"
    RESULTS_DIR:       str = "experiments/results"
    TEMPERATURE_EVAL:  float = 0.1    # Fixed for reproducibility

    # ── Paths ────────────────────────────────────────────────
    CORPUS_DIR:    str = "data/processed"
    MODELS_CACHE:  str = "./models_cache"

    class Config:
        env_file = ".env"
        extra    = "allow"

settings = Settings()
