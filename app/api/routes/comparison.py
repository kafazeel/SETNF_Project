"""SLM Comparison Routes"""
import sys, uuid, asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fastapi import APIRouter, HTTPException
from config import settings
from app.models.schemas import (
    CompareRequest, CompareResponse, ModelResponse,
    BenchmarkRequest, BenchmarkResponse, BenchmarkResult, MetricSummary
)
from app.services.rag_service import rag_service

import nltk
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

router  = APIRouter(prefix="/api/v1")
ROUGE   = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
SMOOTH  = SmoothingFunction().method1


@router.post("/compare", response_model=CompareResponse)
async def compare_models(request: CompareRequest):
    """
    Run the same query across selected SLMs and return side-by-side responses.
    Useful for interactive demo and qualitative analysis.
    """
    # Pre-retrieve context once (shared across all models for fairness)
    context   = ""
    passages  = []
    mode      = request.mode.value

    if mode in ["rag", "rag_reranker"]:
        k        = settings.TOP_K_RERANK if mode == "rag_reranker" else request.top_k
        passages = rag_service.retrieve(request.query, top_k=k)
        if mode == "rag_reranker":
            passages = rag_service.rerank(request.query, passages, request.top_k)
        context = rag_service.format_context(passages)

    model_responses = []
    for model_enum in request.models:
        result = rag_service.run_rag_pipeline(
            request.query, model_enum.value, mode
        )
        model_cfg = next(
            (m for m in settings.MODELS if m["ollama"] == model_enum.value),
            {"name": model_enum.value}
        )
        model_responses.append(ModelResponse(
            model_name=model_cfg["name"],
            response=result["response"],
            latency_s=result["latency_s"],
            error=result.get("error")
        ))

    return CompareResponse(
        query=request.query,
        mode=mode,
        responses=model_responses,
        context_used=context[:500] if context else None
    )


@router.post("/benchmark", response_model=BenchmarkResponse)
async def run_benchmark(request: BenchmarkRequest):
    """
    Mini benchmark: run N queries × M models × K modes.
    Returns aggregated metrics. For full benchmark use evaluator.py directly.
    """
    results = []

    for model_enum in request.models:
        model_cfg = next(
            (m for m in settings.MODELS if m["ollama"] == model_enum.value),
            {"name": model_enum.value}
        )
        for mode_enum in request.modes:
            mode = mode_enum.value
            r1_scores, r2_scores, rL_scores, bleu_scores, lat_scores = [], [], [], [], []

            for i, query in enumerate(request.queries):
                result = rag_service.run_rag_pipeline(query, model_enum.value, mode)
                lat_scores.append(result["latency_s"])

                ref = (request.reference_answers[i]
                       if request.reference_answers and i < len(request.reference_answers)
                       else query)

                rs = ROUGE.score(ref, result["response"])
                r1_scores.append(rs["rouge1"].fmeasure)
                r2_scores.append(rs["rouge2"].fmeasure)
                rL_scores.append(rs["rougeL"].fmeasure)

                ref_tok = nltk.word_tokenize(ref.lower())
                gen_tok = nltk.word_tokenize(result["response"].lower())
                bleu    = sentence_bleu([ref_tok], gen_tok, smoothing_function=SMOOTH) if gen_tok else 0
                bleu_scores.append(bleu)

            def avg(lst): return round(sum(lst)/max(len(lst),1), 4)

            results.append(BenchmarkResult(
                model=model_cfg["name"],
                mode=mode,
                metrics=MetricSummary(
                    rouge1_mean=avg(r1_scores),
                    rouge2_mean=avg(r2_scores),
                    rougeL_mean=avg(rL_scores),
                    bleu_mean=avg(bleu_scores),
                    latency_mean=avg(lat_scores)
                )
            ))

    return BenchmarkResponse(num_queries=len(request.queries), results=results)


@router.get("/models/status")
async def models_status():
    """List all available Ollama models and their loaded status."""
    import ollama as ol
    try:
        models_list = ol.list()
        available   = [m.model for m in models_list.models]
        configured  = [m["ollama"] for m in settings.MODELS]
        return {
            "configured": configured,
            "available":  available,
            "ready":      [m for m in configured if m in available],
            "missing":    [m for m in configured if m not in available]
        }
    except Exception as e:
        return {"error": str(e)}
