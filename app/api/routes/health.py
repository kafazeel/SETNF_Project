"""Health Check Routes"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fastapi import APIRouter
import ollama
import torch
from qdrant_client import QdrantClient
from config import settings
from app.models.schemas import HealthResponse

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    # Ollama
    try:
        models = ollama.list()
        available = [m.model for m in models.models]
        ollama_status = "ok"
    except Exception as e:
        available = []
        ollama_status = f"error: {e}"

    # Qdrant
    try:
        client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        client.get_collections()
        qdrant_status = "ok"
    except Exception as e:
        qdrant_status = f"error: {e}"

    # GPU
    gpu_info = None
    if torch.cuda.is_available():
        used  = torch.cuda.memory_allocated(0) / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_info = f"{torch.cuda.get_device_name(0)} | {used:.1f}/{total:.1f} GB used"

    overall = "healthy" if ollama_status == "ok" and qdrant_status == "ok" else "degraded"

    return HealthResponse(
        status=overall, ollama=ollama_status,
        qdrant=qdrant_status, models=available, gpu=gpu_info
    )
