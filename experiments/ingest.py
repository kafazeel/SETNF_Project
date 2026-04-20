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
  ─────────────────────────────────────────────────────────
  Total                                     29,670 chunks

Fixes applied (v3 — final):
  [1] WinError 1314     — local_dir_use_symlinks=False  (no admin needed)
  [2] qdrant-client API — client.query_points()  (replaces removed client.search())
  [3] TRANSFORMERS_CACHE warning — HF_HOME env set at runtime

Usage:
  conda activate setnf
  python experiments/ingest.py              # normal run (idempotent)
  python experiments/ingest.py --reset      # drop & recreate collection
  python experiments/ingest.py --dry-run    # count only, no embedding
  python experiments/ingest.py --verify-only  # print collection stats + smoke test
"""

# ── Fix [1] Windows symlink — before ANY HuggingFace import ──────────────────
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HUGGINGFACE_HUB_DISABLE_SYMLINKS"] = "1"

# ── Fix [3] TRANSFORMERS_CACHE FutureWarning — set HF_HOME at runtime ────────
# Mirrors whatever TRANSFORMERS_CACHE is set to; eliminates the deprecation warning.
if os.environ.get("TRANSFORMERS_CACHE") and not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = os.environ["TRANSFORMERS_CACHE"]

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
from huggingface_hub import snapshot_download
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
MODEL_DIR = BASE_DIR / "models_cache" / "bge-m3"   # local copy, no symlinks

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

HNSW_M            = 32            # Default 16 → higher recall
HNSW_EF_CONSTRUCT = 200           # Default 100 → better index quality

# ── Embedding ─────────────────────────────────────────────────────────────────
BGE_MODEL_ID = "BAAI/bge-m3"
EMBED_BATCH  = 32               # Safe for RTX 5050 (8.5 GB VRAM)
UPSERT_BATCH = 64               # Points per Qdrant upsert call
MAX_TEXT_LEN = 8192             # BGE-M3 max token window
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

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
    All boolean flags default to False so filters never raise on missing fields.
    Integer fields default to -1 (unknown).
    """
    meta = chunk.get("metadata", {})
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
        "time_mins":        int(meta["time_mins"])
                            if meta.get("time_mins") is not None else -1,
        "time_category":    meta.get("time_category", ""),
        "ingredient_count": int(meta["ingredient_count"])
                            if meta.get("ingredient_count") is not None else -1,

        # ── Regional flags ─────────────────────────────────────────────────
        "is_kerala":       bool(meta.get("is_kerala",       False)),
        "is_south_indian": bool(meta.get("is_south_indian", False)),
        "is_north_indian": bool(meta.get("is_north_indian", False)),

        # ── Dietary flags ──────────────────────────────────────────────────
        "is_vegetarian":     bool(meta.get("is_vegetarian",     False)),
        "is_non_vegetarian": bool(meta.get("is_non_vegetarian", False)),
        "is_vegan":          bool(meta.get("is_vegan",          False)),
        "is_jain":           bool(meta.get("is_jain",           False)),

        # ── Nutrition flags ────────────────────────────────────────────────
        "is_high_protein":      bool(meta.get("is_high_protein",      False)),
        "is_high_fiber":        bool(meta.get("is_high_fiber",        False)),
        "is_high_calcium":      bool(meta.get("is_high_calcium",      False)),
        "is_diabetes_friendly": bool(meta.get("is_diabetes_friendly", False)),
        "is_low_calorie":       bool(meta.get("is_low_calorie", False)
                                  or meta.get("is_low_energy", False)),
        "is_low_fat":           bool(meta.get("is_low_fat",    False)),
        "is_low_sodium":        bool(meta.get("is_low_sodium", False)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Collection bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def create_collection(client: QdrantClient, reset: bool = False) -> None:
    exists = any(
        c.name == COLLECTION_NAME
        for c in client.get_collections().collections
    )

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
                on_disk=False,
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

        log.info(
            "Created %d payload indices",
            len(bool_fields) + len(kw_fields) + len(int_fields),
        )
    else:
        log.info(
            "Collection '%s' already exists — use --reset to rebuild",
            COLLECTION_NAME,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Deduplication — idempotent re-runs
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
# Embedding model — Windows-safe download (no symlinks)
# ─────────────────────────────────────────────────────────────────────────────
def download_model() -> Path:
    """
    Download BAAI/bge-m3 as plain file copies into models_cache/bge-m3/.
    Skipped automatically on subsequent runs — checks if folder is non-empty.
    No Developer Mode or admin rights required on Windows.
    """
    if MODEL_DIR.exists() and any(MODEL_DIR.iterdir()):
        log.info("Model already present at %s", MODEL_DIR)
        return MODEL_DIR

    log.info("Downloading %s → %s", BGE_MODEL_ID, MODEL_DIR)
    log.info("First-run only (~2.3 GB). Subsequent runs skip this entirely.")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=BGE_MODEL_ID,
        local_dir=str(MODEL_DIR),
        local_dir_use_symlinks=False,   # Fix [1]: file copies, no symlinks
    )
    log.info("Download complete: %s", MODEL_DIR)
    return MODEL_DIR


def load_model() -> BGEM3FlagModel:
    model_path = download_model()
    log.info("Loading BGE-M3 from %s on %s …", model_path, DEVICE)
    model = BGEM3FlagModel(
        str(model_path),
        use_fp16=(DEVICE == "cuda"),
        device=DEVICE,
    )
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info(
            "GPU: %s | VRAM: %.1f GB | fp16=True",
            torch.cuda.get_device_name(0), vram_gb,
        )
    log.info("Model ready | max_len=%d", MAX_TEXT_LEN)
    return model


def embed_batch(model: BGEM3FlagModel, texts: list[str]) -> np.ndarray:
    """Dense-only BGE-M3 vectors, shape (N, 1024), float32."""
    out = model.encode(
        texts,
        batch_size=EMBED_BATCH,
        max_length=MAX_TEXT_LEN,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    return np.array(out["dense_vecs"], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Ingest one source file
# ─────────────────────────────────────────────────────────────────────────────
def ingest_source(
    client: QdrantClient,
    model: BGEM3FlagModel,
    source_cfg: dict,
    existing_ids: set[str],
) -> dict:
    filepath = source_cfg["file"]
    priority = source_cfg["priority"]
    label    = source_cfg["label"]

    if not filepath.exists():
        log.warning("SKIP — %s not found at %s", label, filepath)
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

    if not new_chunks:
        return {
            "label": label, "total": len(chunks),
            "ingested": 0, "skipped": skip_count, "errors": 0,
        }

    ingested = errors = 0

    for batch_start in tqdm(
        range(0, len(new_chunks), EMBED_BATCH),
        desc=f"  Embedding {label}",
        unit="batch",
    ):
        batch = new_chunks[batch_start: batch_start + EMBED_BATCH]
        texts = [c["text"] for c in batch]

        try:
            vectors = embed_batch(model, texts)
        except Exception as exc:
            log.error("Embed error at batch %d: %s", batch_start, exc)
            errors += len(batch)
            continue

        points = []
        for chunk, vec in zip(batch, vectors):
            payload  = normalise_payload(chunk, priority)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk["id"]))
            points.append(PointStruct(
                id=point_id,
                vector=vec.tolist(),
                payload=payload,
            ))

        for i in range(0, len(points), UPSERT_BATCH):
            sub = points[i: i + UPSERT_BATCH]
            try:
                client.upsert(collection_name=COLLECTION_NAME, points=sub)
                ingested += len(sub)
                for p in sub:
                    existing_ids.add(p.payload["chunk_id"])
            except Exception as exc:
                log.error("Upsert error at offset %d: %s", i, exc)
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
    for ct in [
        "summary", "macros", "vitamins", "minerals", "amino_acids",
        "fatty_acids", "bioactives", "serving_nutrition", "ingredients", "instructions",
    ]:
        n = client.count(
            COLLECTION_NAME,
            count_filter=Filter(must=[
                FieldCondition(key="chunk_type", match=MatchValue(value=ct))
            ]),
        ).count
        if n:
            print(f"    {ct:<22}: {n:,}")

    print(f"\n  Source breakdown:")
    for src in ["IFCT", "INDB", "Kaggle_IndianFoodDataset"]:
        n = client.count(
            COLLECTION_NAME,
            count_filter=Filter(must=[
                FieldCondition(key="source", match=MatchValue(value=src))
            ]),
        ).count
        if n:
            print(f"    {src:<30}: {n:,}")

    print(f"\n  Dietary flags (True count):")
    for flag in [
        "is_kerala", "is_south_indian", "is_north_indian",
        "is_vegetarian", "is_vegan", "is_jain",
        "is_high_protein", "is_high_fiber",
        "is_diabetes_friendly", "is_low_calorie",
    ]:
        n = client.count(
            COLLECTION_NAME,
            count_filter=Filter(must=[
                FieldCondition(key=flag, match=MatchValue(value=True))
            ]),
        ).count
        if n:
            print(f"    {flag:<30}: {n:,}")


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test queries
# Fix [2]: uses client.query_points() — compatible with qdrant-client >= 1.7.0
#          Falls back to client.search() for older versions automatically.
# ─────────────────────────────────────────────────────────────────────────────
def run_test_queries(client: QdrantClient, model: BGEM3FlagModel) -> None:
    test_cases = [
        {
            "query":  "high protein Kerala vegetarian breakfast",
            "filter": Filter(must=[
                FieldCondition(key="is_kerala",     match=MatchValue(value=True)),
                FieldCondition(key="is_vegetarian", match=MatchValue(value=True)),
                FieldCondition(key="chunk_type",    match=MatchValue(value="summary")),
            ]),
        },
        {
            "query":  "diabetes friendly South Indian lunch low calorie",
            "filter": Filter(must=[
                FieldCondition(key="is_south_indian",      match=MatchValue(value=True)),
                FieldCondition(key="is_diabetes_friendly", match=MatchValue(value=True)),
                FieldCondition(key="chunk_type",           match=MatchValue(value="summary")),
            ]),
        },
        {
            "query":  "calcium iron rich vegetarian dinner",
            "filter": Filter(must=[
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
        print(f"\n  Q: \"{tc['query']}\"")

        # ── Fix [2]: query_points() replaces the removed client.search() ──
        try:
            response = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vec.tolist(),
                query_filter=tc["filter"],
                limit=3,
                with_payload=["recipe_name", "source", "chunk_type", "cuisine"],
            )
            hits = response.points

        except AttributeError:
            # Graceful fallback for qdrant-client < 1.7.0
            hits = client.search(
                collection_name=COLLECTION_NAME,
                query_vector=vec.tolist(),
                query_filter=tc["filter"],
                limit=3,
                with_payload=["recipe_name", "source", "chunk_type", "cuisine"],
            )

        if not hits:
            print("    (no results — collection may still be building its index)")
            continue

        for i, r in enumerate(hits, 1):
            p = r.payload
            print(
                f"    {i}. [{p.get('source', '?'):<6}] "
                f"{p.get('recipe_name', '?')}  "
                f"({p.get('chunk_type', '?')})  "
                f"score={r.score:.4f}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="SETNF RAG Ingestion Pipeline  [v3 — final]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments/ingest.py               # normal run (idempotent)
  python experiments/ingest.py --reset       # drop & rebuild collection
  python experiments/ingest.py --dry-run     # count chunks, no GPU/Qdrant
  python experiments/ingest.py --verify-only # collection stats + smoke test
        """,
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Drop and recreate the Qdrant collection before ingesting",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Parse JSON files and count chunks — no embedding, no upsert",
    )
    parser.add_argument(
        "--verify-only", action="store_true",
        help="Print collection stats and smoke-test queries, then exit",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  SETNF — RAG Ingestion Pipeline  [v3 — final]")
    print("=" * 60)
    print(f"  Collection  : {COLLECTION_NAME}")
    print(f"  Model       : {BGE_MODEL_ID}")
    print(f"  Local path  : {MODEL_DIR}")
    print(f"  Device      : {DEVICE}  |  fp16={DEVICE == 'cuda'}")
    print(f"  HNSW        : m={HNSW_M}  ef_construct={HNSW_EF_CONSTRUCT}")
    print(f"  Embed batch : {EMBED_BATCH}  |  Upsert batch: {UPSERT_BATCH}")
    print(f"  Fix [1]     : local_dir_use_symlinks=False (WinError 1314)")
    print(f"  Fix [2]     : client.query_points() (qdrant-client >= 1.7.0)")
    print(f"  Fix [3]     : HF_HOME set from TRANSFORMERS_CACHE if needed")
    if args.dry_run:
        print(f"  Mode        : DRY-RUN (no embedding / no Qdrant writes)")
    elif args.reset:
        print(f"  Mode        : RESET + FULL INGEST")
    else:
        print(f"  Mode        : INGEST (idempotent — skips existing points)")

    # ── Connect to Qdrant ──────────────────────────────────────────────────
    if not args.dry_run:
        log.info("Connecting to Qdrant at %s:%d …", QDRANT_HOST, QDRANT_PORT)
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=60)
        try:
            client.get_collections()
            log.info("Qdrant connection OK")
        except Exception as exc:
            log.error("Cannot connect to Qdrant: %s", exc)
            log.error(
                "Start Qdrant first:\n"
                "  docker run -d --name qdrant -p 6333:6333 -p 6334:6334 "
                "-v ${PWD}/qdrant_storage:/qdrant/storage qdrant/qdrant"
            )
            sys.exit(1)
    else:
        client = None

    # ── Verify-only mode ───────────────────────────────────────────────────
    if args.verify_only:
        verify_collection(client)
        model = load_model()
        run_test_queries(client, model)
        return

    # ── Check source JSON files ────────────────────────────────────────────
    missing = [s["file"] for s in SOURCES if not s["file"].exists()]
    if missing:
        log.error("Missing processed JSON files:")
        for p in missing:
            log.error("  %s", p)
        log.error(
            "Run preprocessing scripts first:\n"
            "  python experiments/preprocess_ifct.py\n"
            "  python experiments/preprocess_indb.py\n"
            "  python experiments/preprocess_kaggle.py"
        )
        sys.exit(1)

    # ── Dry-run: count only ────────────────────────────────────────────────
    if args.dry_run:
        print(f"\n  {'Source':<30} {'Chunks':>8}")
        print(f"  {'─'*40}")
        total = 0
        for s in SOURCES:
            with open(s["file"], "r", encoding="utf-8") as f:
                n = len(json.load(f).get("chunks", []))
            print(f"  {s['label']:<30} {n:>8,}")
            total += n
        print(f"  {'─'*40}")
        print(f"  {'TOTAL':<30} {total:>8,}")
        print(f"\n  Dry-run complete — no data written.\n")
        return

    # ── Prepare collection ─────────────────────────────────────────────────
    create_collection(client, reset=args.reset)

    # ── Deduplication scan ─────────────────────────────────────────────────
    log.info("Scanning existing points for deduplication …")
    t0 = time.time()
    existing_ids = get_existing_ids(client)
    log.info(
        "%d points already in collection  (%.1fs)",
        len(existing_ids), time.time() - t0,
    )

    # ── Load embedding model ───────────────────────────────────────────────
    model = load_model()

    # ── Ingest each source ─────────────────────────────────────────────────
    t_start = time.time()
    results = []
    for src in SOURCES:
        r = ingest_source(client, model, src, existing_ids)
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
        print(
            f"  {r['label']:<30} {r['total']:>7,} {r['ingested']:>9,}"
            f" {r['skipped']:>8,} {r['errors']:>7,}"
        )
    print(f"  {'─'*63}")
    tot  = sum(r["total"]   for r in results)
    skip = sum(r["skipped"] for r in results)
    print(
        f"  {'TOTAL':<30} {tot:>7,} {total_ingested:>9,}"
        f" {skip:>8,} {total_errors:>7,}"
    )

    if total_errors:
        log.warning("%d errors occurred — check logs above", total_errors)

    # ── Verify & smoke test ────────────────────────────────────────────────
    verify_collection(client)
    run_test_queries(client, model)

    print(f"\n  Qdrant Dashboard : http://localhost:{QDRANT_PORT}/dashboard")
    print(f"  FastAPI server   : uvicorn app.main:app --reload --port 8000")
    print(f"  Safe to re-run   : existing points are skipped automatically\n")


if __name__ == "__main__":
    main()
