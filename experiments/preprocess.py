"""
SETNF — Advanced Data Preprocessing Pipeline
Handles CSV, PDF, JSON, and plain text sources.
Applies semantic chunking with metadata enrichment for BGE-M3 + Qdrant.

Usage:
    conda activate setnf
    python experiments/preprocess.py
"""
import re, json, csv, uuid
from pathlib import Path
from typing import Optional
import pandas as pd
from loguru import logger
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader


# ── Configuration ────────────────────────────────────────────────
CHUNK_SIZE    = 400   # tokens — optimal for BGE-M3 + nutrition Q&A
CHUNK_OVERLAP = 80    # ~20% overlap preserves context across boundaries
OUTPUT_DIR    = Path("data/processed")
CORPUS_DIR    = Path("data/corpus")

# Category tags auto-assigned by source subfolder name
CATEGORY_MAP = {
    "indb":         "Indian Nutrient Databank",
    "ifct":         "ICMR Food Composition",
    "usda":         "USDA FoodData Central",
    "kaggle":       "Kaggle Indian Food Dataset",
    "kerala":       "Kerala Traditional Food",
    "ayurveda":     "Ayurvedic Nutrition",
    "recipes":      "Recipes and Preparation",
    "research":     "Research Papers",
}

SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", ", ", " ", ""],
    length_function=len,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# TEXT CLEANING
# ═══════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Remove noise while preserving nutritional numbers and units."""
    # Normalise whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Remove page numbers / PDF artifacts
    text = re.sub(r"\bPage\s+\d+\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\f", "\n", text)                    # form feed → newline
    text = re.sub(r"\n{3,}", "\n\n", text)             # collapse blank lines
    # Remove lone special chars but keep nutrition symbols: %, g, mg, mcg, kcal, kJ
    text = re.sub(r"[^\w\s\.,;:\-/()'%°µ]", " ", text)
    text = re.sub(r"  +", " ", text)
    return text.strip()


def nutrition_to_sentence(row: dict, source_tag: str) -> str:
    """
    Convert a CSV row of nutritional values into a descriptive sentence.
    This is the MOST IMPORTANT preprocessing step for RAG —
    embedding a sentence retrieves far better than a raw CSV row.
    """
    name    = row.get("food_name") or row.get("name") or row.get("Food Name") or row.get("item", "Unknown food")
    region  = row.get("region") or row.get("cuisine") or row.get("Region", "")
    category= row.get("category") or row.get("Category") or row.get("food_group", "")

    # Build nutritional facts string
    facts = []
    nutrient_aliases = {
        "energy_kcal":  ["energy_kcal","Energy (kcal)","calories","Calories","energy","kcal"],
        "protein_g":    ["protein_g","Protein (g)","protein","Protein"],
        "carbs_g":      ["carbs_g","Carbohydrate (g)","carbs","Carbohydrates","carbohydrate"],
        "fat_g":        ["fat_g","Total Fat (g)","fat","Fat","total_fat"],
        "fibre_g":      ["fibre_g","Dietary Fibre (g)","fiber","Fibre","dietary_fiber"],
        "calcium_mg":   ["calcium_mg","Calcium (mg)","calcium","Calcium"],
        "iron_mg":      ["iron_mg","Iron (mg)","iron","Iron"],
        "sodium_mg":    ["sodium_mg","Sodium (mg)","sodium","Sodium"],
        "vitamin_c_mg": ["vitamin_c_mg","Vitamin C (mg)","vitamin_c","Vitamin C"],
    }

    unit_map = {
        "energy_kcal": "kcal",
        "protein_g": "g", "carbs_g": "g", "fat_g": "g", "fibre_g": "g",
        "calcium_mg": "mg", "iron_mg": "mg", "sodium_mg": "mg", "vitamin_c_mg": "mg",
    }

    label_map = {
        "energy_kcal": "energy", "protein_g": "protein", "carbs_g": "carbohydrates",
        "fat_g": "fat", "fibre_g": "dietary fibre", "calcium_mg": "calcium",
        "iron_mg": "iron", "sodium_mg": "sodium", "vitamin_c_mg": "vitamin C",
    }

    for key, aliases in nutrient_aliases.items():
        for alias in aliases:
            val = row.get(alias)
            if val not in (None, "", "N/A", "nan"):
                try:
                    numeric = float(str(val).replace(",","").strip())
                    facts.append(f"{label_map[key]} {numeric}{unit_map[key]}")
                    break
                except (ValueError, TypeError):
                    pass

    region_str   = f" from {region} cuisine" if region else ""
    category_str = f" ({category})" if category else ""
    facts_str    = ", ".join(facts) if facts else "nutritional data not specified"

    sentence = (
        f"{name}{region_str}{category_str} contains per 100g serving: {facts_str}. "
        f"Source: {source_tag}."
    )
    return sentence


# ═══════════════════════════════════════════════════════════════
# FORMAT-SPECIFIC LOADERS
# ═══════════════════════════════════════════════════════════════

def process_csv_nutrition(file_path: Path, category: str) -> list[dict]:
    """Load CSV nutrition data → convert each row to a descriptive sentence → chunk."""
    chunks = []
    source_tag = CATEGORY_MAP.get(category, category)

    try:
        # Try multiple encodings common in Indian nutrition datasets
        for enc in ["utf-8", "latin-1", "cp1252"]:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            logger.warning(f"Cannot decode {file_path.name}")
            return []

        # Clean column names
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        logger.info(f"  CSV: {file_path.name} | {len(df)} rows | cols: {list(df.columns[:8])}")

        sentences = []
        for _, row in df.iterrows():
            row_dict   = {k: str(v) for k, v in row.items() if pd.notna(v)}
            # Restore original column names for nutrient_aliases lookup
            row_orig   = dict(zip(df.columns, row.values))
            sentence   = nutrition_to_sentence(row_orig, source_tag)
            sentences.append(sentence)

        # Group sentences into batches of 5 per chunk for context density
        batch_size = 5
        for i in range(0, len(sentences), batch_size):
            batch_text = "\n".join(sentences[i:i+batch_size])
            batch_text = clean_text(batch_text)
            if len(batch_text) < 50:
                continue
            chunks.append({
                "id":       str(uuid.uuid4()),
                "text":     batch_text,
                "source":   file_path.name,
                "category": source_tag,
                "type":     "nutrition_facts",
                "rows":     min(batch_size, len(sentences)-i),
            })

        logger.success(f"  ✓ {file_path.name}: {len(chunks)} chunks from {len(df)} rows")
        return chunks

    except Exception as e:
        logger.error(f"  ✗ CSV error {file_path.name}: {e}")
        return []


def process_pdf(file_path: Path, category: str) -> list[dict]:
    """Load PDF → clean → smart chunk preserving section boundaries."""
    chunks = []
    source_tag = CATEGORY_MAP.get(category, category)

    try:
        loader = PyPDFLoader(str(file_path))
        pages  = loader.load()
        logger.info(f"  PDF: {file_path.name} | {len(pages)} pages")

        full_text = " ".join([clean_text(p.page_content) for p in pages if p.page_content.strip()])
        raw_chunks = SPLITTER.split_text(full_text)

        for i, chunk_text in enumerate(raw_chunks):
            if len(chunk_text.strip()) < 80:  # Skip trivially small chunks
                continue
            chunks.append({
                "id":       str(uuid.uuid4()),
                "text":     chunk_text.strip(),
                "source":   file_path.name,
                "category": source_tag,
                "type":     "document",
                "chunk_no": i,
            })

        logger.success(f"  ✓ {file_path.name}: {len(chunks)} chunks")
        return chunks

    except Exception as e:
        logger.error(f"  ✗ PDF error {file_path.name}: {e}")
        return []


def process_text(file_path: Path, category: str) -> list[dict]:
    """Load TXT/MD → clean → chunk."""
    chunks = []
    source_tag = CATEGORY_MAP.get(category, category)

    try:
        for enc in ["utf-8", "latin-1"]:
            try:
                text = file_path.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            return []

        text       = clean_text(text)
        raw_chunks = SPLITTER.split_text(text)

        for i, chunk_text in enumerate(raw_chunks):
            if len(chunk_text.strip()) < 80:
                continue
            chunks.append({
                "id":       str(uuid.uuid4()),
                "text":     chunk_text.strip(),
                "source":   file_path.name,
                "category": source_tag,
                "type":     "text",
                "chunk_no": i,
            })

        logger.success(f"  ✓ {file_path.name}: {len(chunks)} chunks")
        return chunks

    except Exception as e:
        logger.error(f"  ✗ TXT error {file_path.name}: {e}")
        return []


def process_json_indb(file_path: Path, category: str) -> list[dict]:
    """
    Handle INDB / structured JSON nutrition files.
    Each item → descriptive sentence.
    """
    chunks = []
    source_tag = CATEGORY_MAP.get(category, category)

    try:
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)

        items = data if isinstance(data, list) else data.get("foods", data.get("items", []))
        sentences = []

        for item in items:
            if isinstance(item, dict):
                sentence = nutrition_to_sentence(item, source_tag)
                sentences.append(sentence)

        for i in range(0, len(sentences), 5):
            batch_text = "\n".join(sentences[i:i+5])
            if len(batch_text) < 50:
                continue
            chunks.append({
                "id":       str(uuid.uuid4()),
                "text":     clean_text(batch_text),
                "source":   file_path.name,
                "category": source_tag,
                "type":     "nutrition_facts",
                "rows":     min(5, len(sentences)-i),
            })

        logger.success(f"  ✓ {file_path.name}: {len(chunks)} chunks from {len(items)} items")
        return chunks

    except Exception as e:
        logger.error(f"  ✗ JSON error {file_path.name}: {e}")
        return []


# ═══════════════════════════════════════════════════════════════
# DEDUPLICATION
# ═══════════════════════════════════════════════════════════════

def deduplicate(chunks: list[dict], threshold: float = 0.92) -> list[dict]:
    """
    Remove near-duplicate chunks using Jaccard similarity on trigrams.
    Essential for nutrition datasets where the same food may appear
    in multiple sources with minor wording differences.
    """
    def trigrams(text: str) -> set:
        words = text.lower().split()
        return set(zip(words, words[1:], words[2:])) if len(words) >= 3 else set(words)

    unique = []
    seen_trigrams = []

    for chunk in chunks:
        tg = trigrams(chunk["text"])
        is_dup = False
        for seen in seen_trigrams:
            if not tg or not seen:
                continue
            jaccard = len(tg & seen) / len(tg | seen)
            if jaccard > threshold:
                is_dup = True
                break
        if not is_dup:
            unique.append(chunk)
            seen_trigrams.append(tg)

    removed = len(chunks) - len(unique)
    logger.info(f"  Deduplication: {len(chunks)} → {len(unique)} chunks ({removed} duplicates removed)")
    return unique


# ═══════════════════════════════════════════════════════════════
# METADATA ENRICHMENT
# ═══════════════════════════════════════════════════════════════

KERALA_KEYWORDS = [
    "kerala", "keralite", "malayali", "kochi", "trivandrum", "thrissur",
    "karimeen", "kappa", "tapioca", "puttu", "kadala", "avial", "sambar",
    "nendran", "sadya", "onam", "payasam", "meen curry", "chembu",
    "cherupayar", "uluva", "muringa", "moringa", "jackfruit", "chakka",
    "coconut", "toddy", "appam", "idiyappam", "pathiri", "biriyani",
]

SOUTH_INDIAN_KEYWORDS = [
    "south india", "tamil", "telugu", "kannada", "andhra", "karnataka",
    "idli", "dosa", "rasam", "kootu", "poriyal", "upma", "uttapam",
    "ragi", "jowar", "tamarind", "curry leaves", "mustard seeds",
]

DIABETES_KEYWORDS = [
    "glycaemic", "glycemic", "gi index", "blood sugar", "insulin",
    "diabetic", "diabetes", "low gi", "high gi", "resistant starch",
]

def enrich_metadata(chunk: dict) -> dict:
    """Tag chunks with semantic flags for better filtered retrieval."""
    text_lower = chunk["text"].lower()

    chunk["is_kerala"]      = any(kw in text_lower for kw in KERALA_KEYWORDS)
    chunk["is_south_indian"]= any(kw in text_lower for kw in SOUTH_INDIAN_KEYWORDS)
    chunk["is_diabetes"]    = any(kw in text_lower for kw in DIABETES_KEYWORDS)
    chunk["has_numbers"]    = bool(re.search(r"\d+\.?\d*\s*(g|mg|mcg|kcal|kj|%)", text_lower))
    chunk["word_count"]     = len(chunk["text"].split())
    chunk["quality_score"]  = (
        0.4 * int(chunk["has_numbers"]) +
        0.3 * int(chunk["is_kerala"] or chunk["is_south_indian"]) +
        0.3 * min(chunk["word_count"] / 100, 1.0)
    )
    return chunk


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_preprocessing() -> list[dict]:
    logger.info("=" * 60)
    logger.info("SETNF — Data Preprocessing Pipeline")
    logger.info("=" * 60)

    all_chunks = []

    if not CORPUS_DIR.exists():
        logger.warning(f"Corpus dir not found: {CORPUS_DIR}. Creating with sample data...")
        CORPUS_DIR.mkdir(parents=True, exist_ok=True)
        kerala_dir = CORPUS_DIR / "kerala"
        kerala_dir.mkdir(exist_ok=True)
        sample_file = kerala_dir / "kerala_nutrition_basics.txt"
        sample_file.write_text(
            "Red rice (Matta rice / Rosematta) is a staple grain in Kerala. "
            "Per 100g it contains approximately 7.5g protein, 76g carbohydrates, 1.9g fat, "
            "2.8g dietary fibre, and 350 kcal energy. It has a glycaemic index of 55-60, "
            "lower than polished white rice, due to its retained bran layer.\n\n"
            "Drumstick leaves (Moringa oleifera / Murungakeerai) are called a superfood "
            "in Ayurvedic traditions. Per 100g fresh leaves: 9.8g protein, 92mg vitamin C, "
            "28mg iron, 440mg calcium, 220mg phosphorus, and 6780 IU vitamin A. "
            "They are used in Kerala sambar and thoran.\n\n"
            "Karimeen (Pearl spot / Etroplus suratensis) is a prized freshwater fish in Kerala. "
            "Per 100g: 21g protein, 4.5g fat, 0g carbohydrates, 120 kcal, 65mg calcium, "
            "250mg phosphorus, and significant omega-3 fatty acids (EPA+DHA combined 1.2g).\n\n"
            "Kerala Nendran banana is richer than regular banana. Per 100g: 1.3g protein, "
            "32g carbohydrates, 0.4g fat, 130 kcal, 400mg potassium, 0.6mg vitamin B6. "
            "Unripe Nendran is used as a vegetable (kaya mezhukkupuratti) while ripe form "
            "is eaten as fruit or made into chips (upperi).\n\n"
            "Ragi (Finger millet / Eleusine coracana) is the richest cereal source of calcium. "
            "Per 100g: 7.3g protein, 72g carbohydrates, 1.3g fat, 344mg calcium, 3.9mg iron, "
            "3.6g dietary fibre, 328 kcal. Glycaemic index: 54 (low GI). "
            "Used in Kerala as ragi kanji (porridge), ragi puttu, and ragi dosa.",
            encoding="utf-8"
        )
        logger.info(f"Sample file created: {sample_file}")

    # Process each subfolder
    for subfolder in sorted(CORPUS_DIR.iterdir()):
        if not subfolder.is_dir():
            continue
        category = subfolder.name.lower()
        logger.info(f"\n── Processing folder: {subfolder.name} ──")

        for file_path in sorted(subfolder.rglob("*")):
            if file_path.is_dir():
                continue
            suffix = file_path.suffix.lower()

            if suffix == ".csv":
                chunks = process_csv_nutrition(file_path, category)
            elif suffix == ".pdf":
                chunks = process_pdf(file_path, category)
            elif suffix in (".txt", ".md"):
                chunks = process_text(file_path, category)
            elif suffix == ".json":
                chunks = process_json_indb(file_path, category)
            else:
                continue

            all_chunks.extend(chunks)

    logger.info(f"\nTotal raw chunks: {len(all_chunks)}")

    # Enrich metadata
    all_chunks = [enrich_metadata(c) for c in all_chunks]

    # Sort by quality score (best chunks first)
    all_chunks.sort(key=lambda x: x["quality_score"], reverse=True)

    # Deduplicate
    all_chunks = deduplicate(all_chunks)

    # Filter minimum quality threshold
    before = len(all_chunks)
    all_chunks = [c for c in all_chunks if c["word_count"] >= 20]
    logger.info(f"Quality filter: {before} → {len(all_chunks)} chunks (min 20 words)")

    # Save processed chunks
    out_path = OUTPUT_DIR / "processed_chunks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    # Save stats
    kerala_count = sum(1 for c in all_chunks if c["is_kerala"])
    with_numbers  = sum(1 for c in all_chunks if c["has_numbers"])
    avg_words     = sum(c["word_count"] for c in all_chunks) / max(len(all_chunks),1)

    stats = {
        "total_chunks":    len(all_chunks),
        "kerala_chunks":   kerala_count,
        "chunks_with_nums": with_numbers,
        "avg_words":       round(avg_words, 1),
        "sources":         list(set(c["source"] for c in all_chunks)),
        "categories":      list(set(c["category"] for c in all_chunks)),
    }

    with open(OUTPUT_DIR / "preprocessing_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    logger.success("=" * 60)
    logger.success(f"Preprocessing complete!")
    logger.success(f"  Total chunks  : {stats['total_chunks']}")
    logger.success(f"  Kerala chunks : {stats['kerala_chunks']}")
    logger.success(f"  With numbers  : {stats['chunks_with_nums']}")
    logger.success(f"  Avg word count: {stats['avg_words']}")
    logger.success(f"  Output        : {out_path}")
    return all_chunks


if __name__ == "__main__":
    run_preprocessing()
