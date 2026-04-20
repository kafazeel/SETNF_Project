#!/usr/bin/env python3
"""
SETNF — Kaggle Indian Food Dataset Preprocessing
==================================================
Input:
  data/corpus/kaggle/Cleaned_Indian_Food_Dataset.csv

Output:
  data/processed/kaggle_food_chunks.json    — 20,136 chunks (3 types)

Columns used (4 of 9):
  TranslatedRecipeName   → recipe identity
  TranslatedIngredients  → ingredient list with quantities  → ingredients chunk
  TranslatedInstructions → step-by-step method             → instructions chunk(s)
  Cleaned-Ingredients    → normalised ingredient list       → metadata flags
  Cuisine                → cuisine label                    → metadata filter
  TotalTimeInMins        → cooking time                     → metadata filter
  Ingredient-count       → ingredient count                 → metadata
  URL                    → recipe reference link

Columns DROPPED:
  image-url   → decorative image link; no nutrition or cooking value

Chunk types:
  summary      — name, cuisine, method, time, ingredient preview, dietary flags, URL
  ingredients  — full ingredient list with original quantities (e.g. "2 tbsp besan")
  instructions — step-by-step method (split into 2 parts if >1200 chars for dense embedding)

Metadata filters available in Qdrant:
  is_kerala, is_south_indian, is_north_indian, is_vegetarian, is_non_vegetarian,
  is_vegan, is_jain, is_diabetes_friendly, cooking_method, time_category,
  cuisine, ingredient_count, time_mins

Usage:
  conda activate setnf
  python experiments/preprocess_kaggle.py
"""

import json, re, sys
from pathlib import Path
from collections import defaultdict

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "corpus" / "kaggle"
OUT_DIR  = BASE_DIR / "data" / "processed"
CSV_FILE = DATA_DIR / "Cleaned_Indian_Food_Dataset.csv"
OUT_FILE = OUT_DIR  / "kaggle_food_chunks.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Keyword / Cuisine sets ─────────────────────────────────────────────────
KERALA_CUISINES       = {"Kerala Recipes"}
SOUTH_INDIAN_CUISINES = {"South Indian Recipes","Tamil Nadu","Karnataka",
                          "Kerala Recipes","Chettinad","Mangalorean","Andhra"}
NORTH_INDIAN_CUISINES = {"North Indian Recipes","Punjabi","Rajasthani",
                          "Kashmiri","Mughlai"}
NON_VEG_KW  = ["chicken","mutton","lamb","beef","pork","fish","prawn","shrimp",
                "crab","egg","tuna","salmon","sardine","mince","keema","meat",
                "bacon","ham","turkey","duck"]
VEGAN_EXCL  = NON_VEG_KW + ["milk","cream","butter","ghee","paneer",
                               "curd","yogurt","cheese","honey"]
DIABETES_KW = ["bitter gourd","karela","fenugreek","methi","ragi","amla",
                "turmeric","drumstick","ash gourd","oats","barley",
                "moong","sprout","moringa"]
JAIN_EXCL   = NON_VEG_KW + ["onion","garlic","potato","carrot","beetroot","radish"]

# ── Helpers ────────────────────────────────────────────────────────────────
def kw_hit(text, kws):
    t = str(text).lower()
    return any(k in t for k in kws)

def clean(t):
    return re.sub(r'\s+', ' ', str(t)).strip()

def time_cat(mins):
    if mins <= 0:   return "unknown"
    if mins <= 15:  return "quick_15min"
    if mins <= 30:  return "quick_30min"
    if mins <= 60:  return "medium_1hr"
    if mins <= 120: return "long_2hr"
    return "very_long"

def cooking_method(text):
    t = str(text).lower()
    if any(k in t for k in ["pressure cook","cooker","whistle"]): return "pressure_cooking"
    if any(k in t for k in ["deep fry","deep-fry","kadai"]):      return "deep_frying"
    if any(k in t for k in ["steam","steamer"]):                  return "steaming"
    if any(k in t for k in ["bake","oven","preheat"]):            return "baking"
    if any(k in t for k in ["grill","tawa","griddle","tandoor"]): return "grilling"
    if "saute" in t or "stir fry" in t:                           return "sauteing"
    if any(k in t for k in ["boil","simmer"]):                    return "boiling"
    return "mixed"

def parse_ings(s):
    return [i.strip() for i in str(s).split(',') if i.strip()]

# ── Metadata builder ───────────────────────────────────────────────────────
def build_meta(row):
    cuisine = str(row["Cuisine"]).strip()
    cleaned = str(row["Cleaned-Ingredients"]).lower()
    is_nv   = kw_hit(cleaned, NON_VEG_KW)
    return {
        "recipe_name":        clean(row["TranslatedRecipeName"]),
        "cuisine":            cuisine,
        "is_kerala":          cuisine in KERALA_CUISINES,
        "is_south_indian":    cuisine in SOUTH_INDIAN_CUISINES,
        "is_north_indian":    cuisine in NORTH_INDIAN_CUISINES,
        "is_vegetarian":      not is_nv,
        "is_non_vegetarian":  is_nv,
        "is_vegan":           not kw_hit(cleaned, VEGAN_EXCL),
        "is_diabetes_friendly": kw_hit(cleaned, DIABETES_KW),
        "is_jain":            not kw_hit(cleaned, JAIN_EXCL),
        "cooking_method":     cooking_method(row["TranslatedInstructions"]),
        "time_mins":          int(row["TotalTimeInMins"]),
        "time_category":      time_cat(int(row["TotalTimeInMins"])),
        "ingredient_count":   int(row["Ingredient-count"]),
        "recipe_url":         str(row["URL"]).strip(),
        "source":             "Kaggle_IndianFoodDataset",
        "data_quality":       "community_verified",
    }

# ── Chunk builders ─────────────────────────────────────────────────────────
def build_summary(row, meta, ings):
    name    = meta["recipe_name"]
    cuisine = meta["cuisine"]
    method  = meta["cooking_method"].replace("_"," ")
    prev    = ings[:8]
    prev_s  = ", ".join(i.title() for i in prev)
    if len(ings) > 8: prev_s += f" + {len(ings)-8} more"
    flags = []
    if meta["is_kerala"]:          flags.append("Kerala cuisine")
    elif meta["is_south_indian"]:  flags.append("South Indian cuisine")
    elif meta["is_north_indian"]:  flags.append("North Indian cuisine")
    if meta["is_vegan"]:           flags.append("vegan")
    elif meta["is_vegetarian"]:    flags.append("vegetarian")
    if meta["is_non_vegetarian"]:  flags.append("non-vegetarian")
    if meta["is_jain"]:            flags.append("Jain-friendly")
    if meta["is_diabetes_friendly"]: flags.append("diabetes-friendly ingredients")
    t  = f"{name}\n"
    t += f"Cuisine: {cuisine} | Cooking method: {method} | Total time: {meta['time_mins']} mins\n"
    t += f"Ingredients ({meta['ingredient_count']}): {prev_s}.\n"
    if flags: t += f"Dietary profile: {';'.join(flags)}.\n"
    t += f"Source: Kaggle Indian Food Dataset | Reference: {meta['recipe_url']}"
    return t

def build_ingredients(row, meta):
    raw   = clean(row["TranslatedIngredients"])
    lines = [f"  {i.strip()}" for i in raw.split(",") if i.strip()]
    if not lines: return None
    method = meta["cooking_method"].replace("_"," ")
    t  = f"{meta['recipe_name']} — Ingredients with Quantities\n"
    t += f"(Cuisine: {meta['cuisine']} | Method: {method} | Source: Kaggle)\n"
    return t + "\n".join(lines)

def build_instructions(base_id, name, meta, instr):
    method = meta["cooking_method"].replace("_"," ")
    header = (f"{name} — Cooking Instructions\n"
              f"(Cuisine: {meta['cuisine']} | Method: {method} | "
              f"Time: {meta['time_mins']} mins | Source: Kaggle)\n")
    results = []
    if len(instr) > 1200:
        mid = len(instr) // 2
        sp  = instr.rfind('.', mid-200, mid+200)
        if sp == -1: sp = mid
        parts = [instr[:sp+1].strip(), instr[sp+1:].strip()]
        for pi, pt in enumerate(parts, 1):
            if len(pt) > 100:
                results.append({
                    "id":   f"{base_id}_instructions_p{pi}",
                    "text": f"{name} — Cooking Instructions (Part {pi}/2)\n" +
                            header.split("\n",1)[1] + pt,
                    "chunk_type": "instructions",
                })
    else:
        if len(instr) > 50:
            results.append({
                "id":   f"{base_id}_instructions",
                "text": header + instr,
                "chunk_type": "instructions",
            })
    return results

# ── Main ───────────────────────────────────────────────────────────────────
def preprocess():
    print("\n" + "="*60)
    print("  SETNF — Kaggle Indian Food Dataset Preprocessor")
    print("="*60)

    if not CSV_FILE.exists():
        print(f"  ERROR: {CSV_FILE} not found.")
        sys.exit(1)

    print("\n[1/3] Loading CSV...")
    df = pd.read_csv(CSV_FILE)
    print(f"  Rows: {len(df):,}  |  Columns: {len(df.columns)}")
    print(f"  Dropping 'image-url' column (decorative, no RAG value)")

    print("\n[2/3] Building chunks...")
    chunks = []
    stats  = {k:0 for k in ["summary","ingredients","instructions","skipped","duplicates"]}
    seen   = set()
    kerala=south=north=veg=nonveg=vegan=0

    for idx, row in df.iterrows():
        name = clean(row["TranslatedRecipeName"])
        if not name or name.lower()=="nan": stats["skipped"]+=1; continue
        dk = name + str(row["TranslatedIngredients"])[:50]
        if dk in seen: stats["duplicates"]+=1; continue
        seen.add(dk)

        ings = parse_ings(row["Cleaned-Ingredients"])
        meta = build_meta(row)
        base = f"KAGGLE_{idx:05d}"

        if meta["is_kerala"]:       kerala  += 1
        if meta["is_south_indian"]: south   += 1
        if meta["is_north_indian"]: north   += 1
        if meta["is_vegetarian"]:   veg     += 1
        else:                       nonveg  += 1
        if meta["is_vegan"]:        vegan   += 1

        # summary
        chunks.append({"id": f"{base}_summary", "text": build_summary(row, meta, ings),
                       "chunk_type": "summary", "metadata": {**meta,"chunk_type":"summary"}})
        stats["summary"] += 1

        # ingredients
        t = build_ingredients(row, meta)
        if t:
            chunks.append({"id": f"{base}_ingredients", "text": t,
                           "chunk_type": "ingredients",
                           "metadata": {**meta,"chunk_type":"ingredients"}})
            stats["ingredients"] += 1

        # instructions
        instr_chunks = build_instructions(base, name, meta,
                                           clean(row["TranslatedInstructions"]))
        for ic in instr_chunks:
            chunks.append({**ic, "metadata": {**meta,"chunk_type":"instructions"}})
            stats["instructions"] += 1

    print("\n[3/3] Saving JSON...")
    output = {
        "source":              "Kaggle — Cleaned Indian Food Dataset",
        "authority":           "Archana's Kitchen & community verified Indian recipes",
        "total_recipes":       len(df),
        "total_chunks":        len(chunks),
        "kerala_recipes":      kerala,
        "south_indian_recipes":south,
        "north_indian_recipes":north,
        "vegetarian_recipes":  veg,
        "non_veg_recipes":     nonveg,
        "vegan_recipes":       vegan,
        "cuisines":            df["Cuisine"].value_counts().to_dict(),
        "stats":               stats,
        "chunks":              chunks,
    }
    OUT_FILE.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "="*60)
    print("  Kaggle Preprocessing Complete")
    print("="*60)
    print(f"  Total recipes : {len(df):,}")
    print(f"  Total chunks  : {len(chunks):,}")
    print(f"  Kerala        : {kerala}  |  South Indian: {south}")
    print(f"  Vegetarian    : {veg}  |  Non-veg: {nonveg}  |  Vegan: {vegan}")
    print(f"  Output        : {OUT_FILE}")
    print(f"  File size     : {OUT_FILE.stat().st_size//1024:,} KB")
    for k,v in sorted(stats.items()): print(f"  {k:<20}: {v}")

if __name__ == "__main__":
    preprocess()
