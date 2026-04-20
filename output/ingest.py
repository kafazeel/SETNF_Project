#!/usr/bin/env python3
"""
SETNF — RAG Ingestion Pipeline
================================
Ingest all 3 preprocessed JSON datasets into a single Qdrant collection
using BAAI/bge-m3 embeddings, optimised for Indian meal-planning RAG.

Sources:
  data/processed/ifct2017_chunks.json      —  3,535 chunks
  data/processed/indb_chunks.json          —  5,999 chunks
  data/processed/kaggle_food_chunks.json   — 20,136 chunks
  ─────────────────────────────────────────────────────
  Total                                     29,670 chunks

Usage:
  conda activate setnf
  python experiments/ingest.py              # normal run
  python experiments/ingest.py --reset      # drop & recreate collection
  python experiments/ingest.py --dry-run    # count only, no embedding
  python experiments/ingest.py --verify-only  # print collection stats
"""

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HnswConfigDiff,
    MatchValue,
    OptimizersConfigDiff,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from tqdm import tqdm

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("setnf.ingest")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
PROCESSED = BASE_DIR / "data" / "processed"

SOURCES = [
    {
        "file":     PROCESSED / "ifct2017_chunks.json",
        "label":    "IFCT-2017",
        "priority": 3,      # Highest — ICMR / NIN authoritative FCT
    },
    {
        "file":     PROCESSED / "indb_chunks.json",
        "label":    "INDB",
        "priority": 2,      # Validated recipe-level nutrient data
    },
    {
        "file":     PROCESSED / "kaggle_food_chunks.json",
        "label":    "Kaggle",
        "priority": 1,      # Community-verified recipes
    },
]

# ── Qdrant ────────────────────────────────────────────────────────────────────
QDRANT_HOST     = "localhost"
QDRANT_PORT     = 6333
COLLECTION_NAME = "setnf_nutrition"
VECTOR_DIM      = 1024            # BGE-M3 dense output dimension
DISTANCE        = Distance.COSINE

# HNSW — tuned for dense food/nutrient domain
HNSW_M            = 32            # Default 16 → higher recall
HNSW_EF_CONSTRUCT = 200           # Default 100 → better index quality

# ── Embedding ─────────────────────────────────────────────────────────────────
BGE_MODEL_NAME  = "BAAI/bge-m3"
EMBED_BATCH     = 32              # Safe for RTX 5050 (4 GB VRAM)
UPSERT_BATCH    = 64              # Points per Qdrant upsert call
MAX_TEXT_LEN    = 8192            # BGE-M3 max token length
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

# ── Chunk-type priority (used by reranker in rag_service.py) ─────────────────
CHUNK_PRIORITY = {
    "summary":           10,
    "macros":             9,
    "serving_nutrition":  8,
    "vitamins":           7,
    "minerals":           7,
    "amino_acids":        6,
    "fatty_acids":        6,
    "bioactives":         5,
    "ingredients":        4,
    "instructions":       3,
}

# ─────────────────────────────────────────────────────────────────────────────
# Payload normaliser — unified schema across all 3 sources
# ─────────────────────────────────────────────────────────────────────────────
def normalise_payload(chunk: dict, source_priority: int) -> dict[str, Any]:
    """
    Flatten chunk + metadata into a single Qdrant payload dict.
    All boolean flags default to False so Qdrant filters never throw on
    missing fields.  Integer fields default to -1 (unknown).
    """
    meta = chunk.get("metadata", {})

    # IFCT uses 'food_name'; INDB/Kaggle use 'recipe_name'
    name = (meta.get("recipe_name") or meta.get("food_name") or "").strip()

    return {
        # ── Identity ──────────────────────────────────────────────────────
        "chunk_id":       chunk["id"],
        "chunk_type":     chunk.get("chunk_type", ""),
        "chunk_priority": CHUNK_PRIORITY.get(chunk.get("chunk_type", ""), 1),
        "text":           chunk["text"],

        # ── Provenance ────────────────────────────────────────────────────
        "source":          meta.get("source", ""),
        "source_label":    meta.get("source_label", ""),
        "source_priority": source_priority,
        "data_quality":    meta.get("data_quality", ""),
        "recipe_name":     name,
        "recipe_url":      meta.get("recipe_url", "") or meta.get("food_code", ""),

        # ── Recipe context (Kaggle / INDB) ────────────────────────────────
        "cuisine":          meta.get("cuisine", ""),
        "cooking_method":   meta.get("cooking_method", ""),
        "time_mins":        int(meta["time_mins"])        if meta.get("time_mins")        is not None else -1,
        "time_category":    meta.get("time_category",    ""),
        "ingredient_count": int(meta["ingredient_count"]) if meta.get("ingredient_count") is not None else -1,

        # ── Regional flags ─────────────────────────────────────────────────
        "is_kerala":        bool(meta.get("is_kerala",       False)),
        "is_south_indian":  bool(meta.get("is_south_indian", False)),
        "is_north_indian":  bool(meta.get("is_north_indian", False)),

        # ── Dietary flags ──────────────────────────────────────────────────
        "is_vegetarian":    bool(meta.get("is_vegetarian",    False)),
        "is_non_vegetarian":bool(meta.get("is_non_vegetarian",False)),
        "is_vegan":         bool(meta.get("is_vegan",         False)),
        "is_jain":          bool(meta.get("is_jain",          False)),

        # ── Nutrition flags ────────────────────────────────────────────────
        "is_high_protein":      bool(meta.get("is_high_protein",      False)),
        "is_high_fiber":        bool(meta.get("is_high_fiber",        False)),
        "is_high_calcium":      bool(meta.get("is_high_calcium",      False)),
        "is_diabetes_friendly": bool(meta.get("is_diabetes_friendly", False)),
        "is_low_calorie":       bool(meta.get("is_low_calorie",  False)
                                  or meta.get("is_low_energy",  False)),
        "is_low_fat":           bool(meta.get("is_low_fat",           False)),
        "is_low_sodium":        bool(meta.get("is_low_sodium",        False)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Collection bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def create_collection(client: QdrantClient, reset: bool = False) -> None:
    exists = any(c.name == COLLECTION_NAME
                 for c in client.get_collections().collections)

    if exists and reset:
        log.info("Dropping existing collection '%s'", COLLECTION_NAME)
        client.delete_collection(COLLECTION_NAME)
        exists = False

    if not exists:
        log.info("Creating collection '%s'", COLLECTION_NAME)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_DIM,
                distance=DISTANCE,
                on_disk=False,          # Vectors in RAM — fast retrieval
            ),
            hnsw_config=HnswConfigDiff(
                m=HNSW_M,
                ef_construct=HNSW_EF_CONSTRUCT,
                full_scan_threshold=10_000,
                on_disk=False,
            ),
            optimizers_config=OptimizersConfigDiff(
                indexing_threshold=20_000,
                memmap_threshold=50_000,
            ),
        )

        # ── Payload indices for fast pre-filtering ─────────────────────────
        bool_fields = [
            "is_kerala", "is_south_indian", "is_north_indian",
            "is_vegetarian", "is_non_vegetarian", "is_vegan", "is_jain",
            "is_high_protein", "is_high_fiber", "is_high_calcium",
            "is_diabetes_friendly", "is_low_calorie", "is_low_fat", "is_low_sodium",
        ]
        for f in bool_fields:
            client.create_payload_index(COLLECTION_NAME, f, PayloadSchemaType.BOOL)

        kw_fields = [
            "chunk_type", "source", "data_quality",
            "cuisine", "cooking_method", "time_category",
        ]
        for f in kw_fields:
            client.create_payload_index(COLLECTION_NAME, f, PayloadSchemaType.KEYWORD)

        int_fields = [
            "time_mins", "ingredient_count", "chunk_priority", "source_priority",
        ]
        for f in int_fields:
            client.create_payload_index(COLLECTION_NAME, f, PayloadSchemaType.INTEGER)

        log.info("Created %d payload indices", len(bool_fields + kw_fields + int_fields))
    else:
        log.info("Collection '%s' already exists  (--reset to rebuild)", COLLECTION_NAME)


# ─────────────────────────────────────────────────────────────────────────────
# Deduplication — scan existing chunk IDs for idempotent re-runs
# ─────────────────────────────────────────────────────────────────────────────
def get_existing_ids(client: QdrantClient) -> set[str]:
    existing: set[str] = set()
    offset = None
    while True:
        result, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            offset=offset,
            with_payload=["chunk_id"],
            with_vectors=False,
        )
        for pt in result:
            if pt.payload and "chunk_id" in pt.payload:
                existing.add(pt.payload["chunk_id"])
        if offset is None:
            break
    return existing


# ─────────────────────────────────────────────────────────────────────────────
# Embedding model
# ─────────────────────────────────────────────────────────────────────────────
def load_model() -> BGEM3FlagModel:
    log.info("Loading %s on %s …", BGE_MODEL_NAME, DEVICE)
    model = BGEM3FlagModel(
        BGE_MODEL_NAME,
        use_fp16=(DEVICE == "cuda"),    # fp16 on GPU, fp32 on CPU
        device=DEVICE,
    )
    log.info("Model ready  |  fp16=%s  |  max_len=%d", DEVICE == "cuda", MAX_TEXT_LEN)
    return model


def embed_batch(model: BGEM3FlagModel, texts: list[str]) -> np.ndarray:
    """Dense-only BGE-M3 vectors, shape (N, 1024), float32."""
    out = model.encode(
        texts,
        batch_size=EMBED_BATCH,
        max_length=MAX_TEXT_LEN,
        return_dense=True,
        return_sparse=False,        # Sparse handled in rag_service.py at query time
        return_colbert_vecs=False,
    )
    return np.array(out["dense_vecs"], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Ingest one source file
# ─────────────────────────────────────────────────────────────────────────────
def ingest_source(
    client: QdrantClient,
    model: BGEM3FlagModel | None,
    source_cfg: dict,
    existing_ids: set[str],
    dry_run: bool = False,
) -> dict:
    filepath = source_cfg["file"]
    priority = source_cfg["priority"]
    label    = source_cfg["label"]

    if not filepath.exists():
        log.warning("SKIP — %s not found", filepath.name)
        return {"label": label, "total": 0, "ingested": 0, "skipped": 0, "errors": 0}

    log.info("─── SOURCE: %s  (priority=%d)", label, priority)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = data.get("chunks", [])
    log.info("  Loaded %d chunks", len(chunks))

    new_chunks = [c for c in chunks if c["id"] not in existing_ids]
    skip_count = len(chunks) - len(new_chunks)
    if skip_count:
        log.info("  Skipping %d already-ingested chunks", skip_count)
    log.info("  To ingest: %d", len(new_chunks))

    if not new_chunks or dry_run:
        return {"label": label, "total": len(chunks),
                "ingested": 0, "skipped": skip_count, "errors": 0}

    ingested = errors = 0

    for batch_start in tqdm(
        range(0, len(new_chunks), EMBED_BATCH),
        desc=f"  {label}",
        unit="batch",
    ):
        batch = new_chunks[batch_start: batch_start + EMBED_BATCH]
        texts = [c["text"] for c in batch]

        # ── Embed ──────────────────────────────────────────────────────────
        try:
            vectors = embed_batch(model, texts)
        except Exception as exc:
            log.error("Embed error at batch %d: %s", batch_start, exc)
            errors += len(batch)
            continue

        # ── Build Qdrant points ────────────────────────────────────────────
        points = []
        for chunk, vec in zip(batch, vectors):
            payload  = normalise_payload(chunk, priority)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk["id"]))
            points.append(PointStruct(
                id=point_id,
                vector=vec.tolist(),
                payload=payload,
            ))

        # ── Upsert in sub-batches ─────────────────────────────────────────
        for i in range(0, len(points), UPSERT_BATCH):
            sub = points[i: i + UPSERT_BATCH]
            try:
                client.upsert(collection_name=COLLECTION_NAME, points=sub)
                ingested += len(sub)
                for p in sub:
                    existing_ids.add(p.payload["chunk_id"])
            except Exception as exc:
                log.error("Upsert error at %d: %s", i, exc)
                errors += len(sub)

    return {
        "label":    label,
        "total":    len(chunks),
        "ingested": ingested,
        "skipped":  skip_count,
        "errors":   errors,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Post-ingest verification
# ─────────────────────────────────────────────────────────────────────────────
def verify_collection(client: QdrantClient) -> None:
    info  = client.get_collection(COLLECTION_NAME)
    count = client.count(COLLECTION_NAME).count

    print(f"\n{'='*60}")
    print(f"  COLLECTION STATS — {COLLECTION_NAME}")
    print(f"{'='*60}")
    print(f"  Total vectors : {count:,}")
    print(f"  Vector dim    : {info.config.params.vectors.size}")
    print(f"  Distance      : {info.config.params.vectors.distance}")
    print(f"  HNSW m        : {info.config.hnsw_config.m}")

    print(f"\n  Chunk type breakdown:")
    for ct in ["summary", "macros", "vitamins", "minerals", "amino_acids",
               "fatty_acids", "bioactives", "serving_nutrition", "ingredients", "instructions"]:
        n = client.count(COLLECTION_NAME, count_filter=Filter(must=[
            FieldCondition(key="chunk_type", match=MatchValue(value=ct))
        ])).count
        if n:
            print(f"    {ct:<22}: {n:,}")

    print(f"\n  Source breakdown:")
    for src in ["IFCT", "INDB", "Kaggle_IndianFoodDataset"]:
        n = client.count(COLLECTION_NAME, count_filter=Filter(must=[
            FieldCondition(key="source", match=MatchValue(value=src))
        ])).count
        if n:
            print(f"    {src:<30}: {n:,}")

    print(f"\n  Dietary flags:")
    for flag in ["is_kerala", "is_south_indian", "is_north_indian",
                  "is_vegetarian", "is_vegan", "is_jain",
                  "is_high_protein", "is_high_fiber",
                  "is_diabetes_friendly", "is_low_calorie"]:
        n = client.count(COLLECTION_NAME, count_filter=Filter(must=[
            FieldCondition(key=flag, match=MatchValue(value=True))
        ])).count
        if n:
            print(f"    {flag:<30}: {n:,}")


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test query — verifies retrieval works after ingestion
# ─────────────────────────────────────────────────────────────────────────────
def run_test_queries(client: QdrantClient, model: BGEM3FlagModel) -> None:
    test_cases = [
        {
            "query":   "high protein Kerala vegetarian breakfast",
            "filter":  Filter(must=[
                FieldCondition(key="is_kerala",     match=MatchValue(value=True)),
                FieldCondition(key="is_vegetarian", match=MatchValue(value=True)),
                FieldCondition(key="chunk_type",    match=MatchValue(value="summary")),
            ]),
        },
        {
            "query":   "diabetes friendly South Indian lunch low calorie",
            "filter":  Filter(must=[
                FieldCondition(key="is_south_indian",    match=MatchValue(value=True)),
                FieldCondition(key="is_diabetes_friendly",match=MatchValue(value=True)),
                FieldCondition(key="chunk_type",         match=MatchValue(value="summary")),
            ]),
        },
        {
            "query":   "calcium iron rich vegetarian dinner recipe",
            "filter":  Filter(must=[
                FieldCondition(key="is_vegetarian", match=MatchValue(value=True)),
                FieldCondition(key="chunk_type",    match=MatchValue(value="macros")),
            ]),
        },
    ]

    print(f"\n{'─'*60}")
    print("  SMOKE TEST QUERIES")
    print(f"{'─'*60}")
    for tc in test_cases:
        vec = embed_batch(model, [tc["query"]])[0]
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=vec.tolist(),
            query_filter=tc["filter"],
            limit=3,
            with_payload=["recipe_name", "source", "chunk_type", "cuisine"],
        )
        print(f"\n  Q: \"{tc['query']}\"")
        for i, r in enumerate(results, 1):
            p = r.payload
            print(f"    {i}. [{p['source']:<6}] {p['recipe_name']}  "
                  f"({p['chunk_type']})  score={r.score:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="SETNF RAG Ingestion Pipeline")
    parser.add_argument("--reset",       action="store_true",
                        help="Drop and recreate the Qdrant collection")
    parser.add_argument("--dry-run",     action="store_true",
                        help="Count chunks only — no embedding, no upsert")
    parser.add_argument("--verify-only", action="store_true",
                        help="Print collection stats and exit")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  SETNF — RAG Ingestion Pipeline")
    print("=" * 60)
    print(f"  Collection  : {COLLECTION_NAME}")
    print(f"  Model       : {BGE_MODEL_NAME}")
    print(f"  Device      : {DEVICE}  |  fp16={DEVICE == 'cuda'}")
    print(f"  HNSW        : m={HNSW_M}  ef_construct={HNSW_EF_CONSTRUCT}")
    print(f"  Embed batch : {EMBED_BATCH}  |  Upsert batch: {UPSERT_BATCH}")
    print(f"  Mode        : {'DRY-RUN' if args.dry_run else 'RESET+INGEST' if args.reset else 'INGEST (idempotent)'}")

    # ── Connect to Qdrant ──────────────────────────────────────────────────
    log.info("Connecting to Qdrant at %s:%d …", QDRANT_HOST, QDRANT_PORT)
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=60)
    try:
        client.get_collections()
        log.info("Qdrant connection OK")
    except Exception as exc:
        log.error("Cannot connect to Qdrant: %s", exc)
        log.error("Start with:  docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant")
        sys.exit(1)

    # ── Verify-only mode ───────────────────────────────────────────────────
    if args.verify_only:
        verify_collection(client)
        return

    # ── Prepare collection ─────────────────────────────────────────────────
    create_collection(client, reset=args.reset)

    # ── Deduplication scan ─────────────────────────────────────────────────
    log.info("Scanning existing points for deduplication …")
    t0 = time.time()
    existing_ids = get_existing_ids(client)
    log.info("%d points already in collection  (%.1fs)", len(existing_ids), time.time() - t0)

    # ── Load embedding model ───────────────────────────────────────────────
    model = None if args.dry_run else load_model()

    # ── Ingest each source ─────────────────────────────────────────────────
    t_start  = time.time()
    results  = []
    for src in SOURCES:
        r = ingest_source(client, model, src, existing_ids, dry_run=args.dry_run)
        results.append(r)

    elapsed        = time.time() - t_start
    total_ingested = sum(r["ingested"] for r in results)
    total_errors   = sum(r["errors"]   for r in results)

    # ── Summary table ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  INGESTION COMPLETE  ({elapsed / 60:.1f} min)")
    print(f"{'='*60}")
    print(f"  {'Source':<30} {'Total':>7} {'Ingested':>9} {'Skipped':>8} {'Errors':>7}")
    print(f"  {'─'*63}")
    for r in results:
        print(f"  {r['label']:<30} {r['total']:>7,} {r['ingested']:>9,} "
              f"{r['skipped']:>8,} {r['errors']:>7,}")
    print(f"  {'─'*63}")
    tot  = sum(r["total"]   for r in results)
    skip = sum(r["skipped"] for r in results)
    print(f"  {'TOTAL':<30} {tot:>7,} {total_ingested:>9,} {skip:>8,} {total_errors:>7,}")

    if total_errors:
        log.warning("%d errors occurred — check logs above", total_errors)

    # ── Verify & smoke test ────────────────────────────────────────────────
    if not args.dry_run:
        verify_collection(client)
        run_test_queries(client, model)

    print(f"\n  Qdrant Dashboard : http://localhost:{QDRANT_PORT}/dashboard")
    print(f"  FastAPI          : uvicorn app.main:app --reload")
    print(f"  Safe to re-run   : existing points are skipped automatically\n")


if __name__ == "__main__":
    main()
