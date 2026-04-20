"""
SETNF Phase 3 — Core SLM Evaluation Engine
4 Models × 3 Modes × 50 Queries = 600 evaluation records

Models:
  1. Phi-3.5-mini-instruct  (phi3.5)
  2. Phi-4-mini-instruct    (phi4-mini)
  3. Qwen2.5-3B-Instruct    (qwen2.5:3b)
  4. Llama-3.2-3B-Instruct  (llama3.2:3b)

Modes:
  1. Zero-Shot  — no context
  2. RAG Only   — BGE-M3 retrieval
  3. RAG+Reranker — BGE-M3 + BGE reranker

Usage:
    conda activate setnf
    python experiments/evaluator.py
"""
import sys, json, time, uuid, gc
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import settings

import torch
import ollama
import numpy as np
import nltk
from loguru import logger
from tqdm import tqdm
from qdrant_client import QdrantClient
from FlagEmbedding import BGEM3FlagModel, FlagReranker
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── GPU Memory Helpers ───────────────────────────────────────────
def gpu_mem_used_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated(0) / 1e6
    return 0.0

def clear_gpu_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

# ── Load Models ──────────────────────────────────────────────────
logger.info("Loading BAAI/bge-m3 embedding model...")
EMBED_MODEL = BGEM3FlagModel(
    settings.EMBED_MODEL,
    use_fp16=True,
    device=settings.EMBED_DEVICE
)
logger.success("BGE-M3 loaded.")

logger.info("Loading BGE Reranker...")
RERANKER = FlagReranker(
    settings.RERANKER_MODEL,
    use_fp16=True,
    device=settings.EMBED_DEVICE
)
logger.success("BGE Reranker loaded.")

QDRANT  = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
ROUGE   = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
SMOOTH  = SmoothingFunction().method1

# ── Prompt Builder ───────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a certified nutritionist specialising in South Indian dietary practices, "
    "particularly Keralite cuisine. Provide accurate, evidence-based nutritional guidance. "
    "Be concise, factual, and structured in your responses. "
    "When specific numbers are asked, provide exact values where possible."
)

def build_messages(query: str, context: str = "") -> list:
    if context:
        user_msg = (
            f"Use the following nutritional information to answer the question:\n\n"
            f"{context}\n\n"
            f"Question: {query}\n\n"
            f"Provide a specific, accurate, concise answer."
        )
    else:
        user_msg = (
            f"Answer this nutrition question based on your knowledge:\n\n"
            f"Question: {query}\n\n"
            f"Provide a specific, accurate, concise answer."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg}
    ]

# ── Retrieval Functions ──────────────────────────────────────────
def retrieve(query: str, top_k: int = settings.TOP_K) -> list:
    q_vec = EMBED_MODEL.encode(
        [query],
        batch_size=1,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )["dense_vecs"][0]

    results = QDRANT.search(
        collection_name=settings.QDRANT_COLLECTION,
        query_vector=q_vec.tolist(),
        limit=top_k,
        with_payload=True
    )
    return [
        {
            "text":   r.payload["text"],
            "score":  round(float(r.score), 4),
            "source": r.payload.get("source", "")
        }
        for r in results
    ]

def rerank(query: str, passages: list, top_k: int = settings.TOP_K) -> list:
    if not passages:
        return passages
    pairs  = [[query, p["text"]] for p in passages]
    scores = RERANKER.compute_score(pairs, normalize=True)
    for p, s in zip(passages, scores):
        p["rerank_score"] = round(float(s), 4)
    ranked = sorted(passages, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]

def format_context(passages: list) -> str:
    return "\n\n".join([
        f"[Doc {i+1} | {p.get('source','N/A')}]\n{p['text']}"
        for i, p in enumerate(passages)
    ])

# ── Metric Computation ───────────────────────────────────────────
def compute_metrics(generated: str, reference: str) -> dict:
    # ROUGE
    rs = ROUGE.score(reference, generated)

    # BLEU
    ref_tok = nltk.word_tokenize(reference.lower())
    gen_tok = nltk.word_tokenize(generated.lower())
    bleu    = sentence_bleu([ref_tok], gen_tok, smoothing_function=SMOOTH) if gen_tok else 0.0

    # Faithfulness proxy — keyword overlap
    ref_set = set(ref_tok)
    gen_set = set(gen_tok)
    faithfulness = len(ref_set & gen_set) / max(len(ref_set), 1)

    # Answer relevancy proxy
    answer_relevancy = min(len(gen_tok) / max(len(ref_tok), 1), 1.0)

    # Completeness — did the answer mention key numbers?
    import re
    ref_nums = set(re.findall(r"\d+\.?\d*", reference))
    gen_nums = set(re.findall(r"\d+\.?\d*", generated))
    num_match = len(ref_nums & gen_nums) / max(len(ref_nums), 1) if ref_nums else 0.0

    return {
        "rouge1_f":         round(rs["rouge1"].fmeasure,  4),
        "rouge2_f":         round(rs["rouge2"].fmeasure,  4),
        "rougeL_f":         round(rs["rougeL"].fmeasure,  4),
        "bleu":             round(bleu,              4),
        "faithfulness":     round(faithfulness,      4),
        "answer_relevancy": round(answer_relevancy,  4),
        "numeric_accuracy": round(num_match,         4),
        "response_words":   len(gen_tok),
        "reference_words":  len(ref_tok),
    }

# ── Generate Response ────────────────────────────────────────────
def generate(model_ollama: str, messages: list) -> tuple[str, float, str | None]:
    start = time.time()
    try:
        resp = ollama.chat(
            model=model_ollama,
            messages=messages,
            options={
                "temperature": settings.TEMPERATURE_EVAL,
                "num_predict": settings.MAX_TOKENS,
                "top_p":       settings.TOP_P,
            }
        )
        text    = resp["message"]["content"].strip()
        latency = round(time.time() - start, 3)
        return text, latency, None
    except Exception as e:
        latency = round(time.time() - start, 3)
        logger.error(f"Generation error ({model_ollama}): {e}")
        return "", latency, str(e)

# ── Main Evaluation Loop ─────────────────────────────────────────
def run_evaluation() -> tuple[list, str]:
    with open(settings.EVAL_QUERIES_PATH) as f:
        queries = json.load(f)

    Path(settings.RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    MODES = {
        "zero_shot":    {"label": "Mode 1: Zero-Shot",     "use_rag": False, "use_reranker": False},
        "rag":          {"label": "Mode 2: RAG Only",      "use_rag": True,  "use_reranker": False},
        "rag_reranker": {"label": "Mode 3: RAG+Reranker",  "use_rag": True,  "use_reranker": True},
    }

    all_results = []

    for model_cfg in settings.MODELS:
        model_key    = model_cfg["key"]
        model_name   = model_cfg["name"]
        model_ollama = model_cfg["ollama"]

        logger.info("=" * 60)
        logger.info(f"Model: {model_name}  ({model_ollama})")
        logger.info("=" * 60)

        # Warm up the model
        try:
            ollama.chat(
                model=model_ollama,
                messages=[{"role":"user","content":"Hello"}],
                options={"num_predict": 5}
            )
            logger.info(f"  Warm-up OK: {model_ollama}")
        except Exception as e:
            logger.warning(f"  Warm-up failed: {e}. Ensure model is pulled.")

        for mode_key, mode_cfg in MODES.items():
            logger.info(f"  Running: {mode_cfg['label']}")
            progress = tqdm(queries, desc=f"  {model_name[:12]} / {mode_key}", ncols=80)

            for q in progress:
                # ── Context retrieval ────────────────────────
                context    = ""
                passages   = []
                retrieval_scores = []

                if mode_cfg["use_rag"]:
                    k = settings.TOP_K_RERANK if mode_cfg["use_reranker"] else settings.TOP_K
                    passages = retrieve(q["query"], top_k=k)

                    if mode_cfg["use_reranker"] and passages:
                        passages = rerank(q["query"], passages, settings.TOP_K)

                    context = format_context(passages)
                    retrieval_scores = [p["score"] for p in passages]

                # ── Generate ─────────────────────────────────
                messages = build_messages(q["query"], context)
                mem_before = gpu_mem_used_mb()
                generated, latency, error = generate(model_ollama, messages)
                mem_delta = gpu_mem_used_mb() - mem_before

                # ── Score ─────────────────────────────────────
                metrics = compute_metrics(generated, q.get("reference_answer", ""))

                record = {
                    "run_id":          str(uuid.uuid4()),
                    "timestamp":       datetime.utcnow().isoformat(),
                    "query_id":        q["id"],
                    "query":           q["query"],
                    "category":        q.get("category", ""),
                    "difficulty":      q.get("difficulty", ""),
                    "model_key":       model_key,
                    "model_name":      model_name,
                    "model_ollama":    model_ollama,
                    "mode":            mode_key,
                    "mode_label":      mode_cfg["label"],
                    "generated":       generated,
                    "reference":       q.get("reference_answer", ""),
                    "context_used":    context[:500] if context else "",
                    "num_passages":    len(passages),
                    "avg_retrieval_score": round(float(np.mean(retrieval_scores)), 4) if retrieval_scores else 0.0,
                    "latency_s":       latency,
                    "gpu_memory_mb":   round(mem_delta, 2),
                    "error":           error,
                    **metrics
                }
                all_results.append(record)

            clear_gpu_cache()

    # Save raw results
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"{settings.RESULTS_DIR}/raw_results_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    logger.success(f"Evaluation complete! {len(all_results)} records → {out_path}")
    return all_results, out_path


if __name__ == "__main__":
    logger.info("SETNF — SLM Comparison Evaluation")
    logger.info(f"Models : {[m['name'] for m in settings.MODELS]}")
    logger.info(f"Queries: {settings.EVAL_QUERIES_PATH}")
    results, path = run_evaluation()
    logger.info(f"Results saved: {path}")
