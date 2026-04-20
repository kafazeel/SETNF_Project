"""SETNF RAG Service — shared retrieval/generation logic"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import settings

import time
import torch
import ollama
from loguru import logger
from qdrant_client import QdrantClient
from FlagEmbedding import BGEM3FlagModel, FlagReranker

class RAGService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def initialise(self):
        if self._initialised:
            return
        logger.info("Initialising RAG Service...")
        self.embed = BGEM3FlagModel(
            settings.EMBED_MODEL, use_fp16=True, device=settings.EMBED_DEVICE
        )
        self.reranker = FlagReranker(
            settings.RERANKER_MODEL, use_fp16=True, device=settings.EMBED_DEVICE
        )
        self.qdrant = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        self._initialised = True
        logger.success("RAG Service ready.")

    def retrieve(self, query: str, top_k: int = settings.TOP_K) -> list:
        vec = self.embed.encode(
            [query], batch_size=1, max_length=512,
            return_dense=True, return_sparse=False, return_colbert_vecs=False
        )["dense_vecs"][0]
        results = self.qdrant.search(
            collection_name=settings.QDRANT_COLLECTION,
            query_vector=vec.tolist(),
            limit=top_k, with_payload=True
        )
        return [{"text": r.payload["text"], "score": float(r.score),
                 "source": r.payload.get("source","")} for r in results]

    def rerank(self, query: str, passages: list, top_k: int = settings.TOP_K) -> list:
        if not passages:
            return passages
        pairs  = [[query, p["text"]] for p in passages]
        scores = self.reranker.compute_score(pairs, normalize=True)
        for p, s in zip(passages, scores):
            p["rerank_score"] = float(s)
        return sorted(passages, key=lambda x: x["rerank_score"], reverse=True)[:top_k]

    def format_context(self, passages: list) -> str:
        return "\n\n".join([
            f"[Source {i+1}]\n{p['text']}" for i, p in enumerate(passages)
        ])

    def generate(self, model_ollama: str, query: str, context: str = "",
                 temperature: float = 0.7, max_tokens: int = 512) -> tuple:
        system_prompt = (
            "You are a certified nutritionist specialising in South Indian and Keralite "
            "dietary practices. Provide accurate, evidence-based nutritional guidance."
        )
        user_msg = (
            f"Based on the following nutritional information:\n\n{context}\n\n"
            f"Answer: {query}"
        ) if context else f"Answer this nutrition question: {query}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_msg}
        ]

        start = time.time()
        try:
            resp = ollama.chat(
                model=model_ollama, messages=messages,
                options={"temperature": temperature, "num_predict": max_tokens}
            )
            return resp["message"]["content"].strip(), round(time.time()-start, 3), None
        except Exception as e:
            return "", round(time.time()-start, 3), str(e)

    def run_rag_pipeline(self, query: str, model_ollama: str, mode: str) -> dict:
        passages = []
        context  = ""

        if mode in ["rag", "rag_reranker"]:
            k = settings.TOP_K_RERANK if mode == "rag_reranker" else settings.TOP_K
            passages = self.retrieve(query, top_k=k)
            if mode == "rag_reranker":
                passages = self.rerank(query, passages, settings.TOP_K)
            context = self.format_context(passages)

        text, latency, error = self.generate(model_ollama, query, context)
        return {
            "response":     text,
            "latency_s":    latency,
            "error":        error,
            "num_passages": len(passages),
            "context":      context[:300] if context else ""
        }

rag_service = RAGService()
