"""
SETNF FastAPI Application Entry Point
Run: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import settings

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from loguru import logger
import torch

from app.services.rag_service import rag_service
from app.api.routes import health, meal_plan, comparison


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──────────────────────────────────────────────
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    rag_service.initialise()
    logger.success("SETNF API ready.")
    yield
    # ── Shutdown ─────────────────────────────────────────────
    logger.info("Shutting down SETNF API...")


app = FastAPI(
    title="SETNF API",
    description=(
        "Smart Eating Tracker with Nutritional Feedback\n\n"
        "Comparative evaluation of 4 SLMs: Phi-3.5-mini, Phi-4-mini, "
        "Qwen2.5-3B, and Llama-3.2-3B with RAG + Qdrant + BAAI/bge-m3"
    ),
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router,     tags=["Health"])
app.include_router(meal_plan.router,  tags=["Meal Plan"])
app.include_router(comparison.router, tags=["SLM Comparison"])

@app.get("/", tags=["Root"])
async def root():
    return {
        "app":     settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs":    "/docs",
        "models":  [m["name"] for m in settings.MODELS]
    }
