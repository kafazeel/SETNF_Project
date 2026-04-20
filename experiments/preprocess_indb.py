#!/usr/bin/env python3
"""
SETNF — INDB Preprocessing Pipeline
======================================
Input files (place in data/corpus/indb/):
  INDB.xlsx                 — 1,014 recipes × 82 nutrients per 100g + per serving
  recipes.xlsx              — 10,271 ingredient rows (recipe_code, food_name, amount, unit)
  recipes_names.xlsx        — Alternate names per recipe
  recipes_servingsize.xlsx  — Serving count, unit, portion size
  recipe_links.xlsx         — URLs for 150 open-source recipes (OSR prefix)

Output:
  data/processed/indb_chunks.json   — 5,999 chunks (6 types × 1,014 recipes)

Chunk types produced:
  summary           — recipe identity, key macros, serving info, ingredients list, dietary flags
  macros            — energy, protein, fat, carbs, fibre, sugars, fatty acid types, cholesterol
  vitamins          — all 16 vitamins (non-zero only)
  minerals          — all 12 minerals (non-zero only)
  serving_nutrition — all key nutrients per serving unit (not per 100g)
  ingredients       — full labelled ingredient list with amounts and units

Usage:
  conda activate setnf
  python experiments/preprocess_indb.py
"""

import json, sys, re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data" / "corpus" / "indb"
OUT_DIR     = BASE_DIR / "data" / "processed"
OUT_FILE    = OUT_DIR  / "indb_chunks.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Keyword lists ─────────────────────────────────────────────────────────────
NON_VEG_INGREDIENTS = [
    "chicken","mutton","lamb","beef","pork","fish","prawn","shrimp","crab",
    "lobster","squid","tuna","salmon","sardine","mackerel","keema","mince",
    "meat","bacon","ham","sausage","turkey","duck","goat","egg","veal",
    "venison","anchovy","clam","scallop","mussel","octopus","eel","bone",
    "liver","kidney","brain","tripe",
]
KERALA_KEYWORDS = [
    "appam","puttu","idiyappam","pathiri","karimeen","kerala","nendran",
    "kappa","tapioca","cassava","konju","meen","avial","thoran","olan",
    "erissery","payasam","kanji","ada","unniyappam","neyyappam","parippu",
    "malabar","thari kanji","nannari","coconut chutney","fish curry",
    "prawn curry","jackfruit","moringa","banana flower","raw banana",
    "kadala","black chana","banana flower",
]
SOUTH_INDIAN_KEYWORDS = [
    "idli","dosa","vada","uttapam","pongal","rasam","sambar","upma",
    "kesari bath","ragi","urad","toor dal","fenugreek","tamarind",
    "coconut","mustard","curry leaves","curd rice","bisi bele","puliyogare",
    "lemon rice","tomato rice","chutney","appam","dhal","rava","poha","aval",
]
DIABETES_KEYWORDS = [
    "bitter gourd","fenugreek","ragi","amla","turmeric","drumstick",
    "ash gourd","cucumber","spinach","oats","oatmeal","barley","methi",
    "karela","jamun","moringa","moong","sprout",
]

SOURCE_LABEL = {
    "asc_manual":          "The Art & Science of Cooking (5th Ed., Elite Publishing, 2007)",
    "bfp_manual":          "Basic Food Preparation: A Complete Manual (4th Ed., Orient BlackSwan, 2011)",
    "open_source_recipes": "Open Source Recipes (verified online sources)",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def kw_match(text, kws):
    t = str(text).lower()
    return any(k in t for k in kws)

def detect_non_veg(ing_names):
    combined = " ".join(str(n).lower() for n in ing_names)
    return any(kw in combined for kw in NON_VEG_INGREDIENTS)

def safe(d, col, default=None):
    v = d.get(col, default)
    if v is None or (isinstance(v, float) and np.isnan(v)): return default
    return v

def fmt(v, d=2):
    if v is None: return None
    try: s = f"{float(v):.{d}f}".rstrip("0").rstrip("."); return s or "0"
    except: return None

# ── Chunk builders ────────────────────────────────────────────────────────────
def build_meta(row, ings, srv_map, link_map):
    code = str(row["food_code"]).strip()
    name = str(row["food_name"]).strip()
    src  = str(row.get("primarysource","")).strip()
    srv  = srv_map.get(code, {})
    combined  = name.lower()
    ing_names = [i["name"] for i in ings]
    ing_text  = " ".join(ing_names).lower()
    is_nonveg = detect_non_veg(ing_names) or "egg" in combined or any("egg" in n.lower() for n in ing_names)
    def _float(x):
        try: return float(x)
        except: return 0.0
    return {
        "recipe_code":         code,
        "recipe_name":         name,
        "source_type":         src,
        "source_label":        SOURCE_LABEL.get(src, src),
        "recipe_url":          link_map.get(code, ""),
        "serving_unit":        str(srv.get("unit","")).strip(),
        "no_of_servings":      float(srv["no_servings"]) if srv.get("no_servings") and not (isinstance(srv.get("no_servings"), float) and np.isnan(srv["no_servings"])) else None,
        "serving_size":        float(srv["size"]) if srv.get("size") and not (isinstance(srv.get("size"), float) and np.isnan(srv["size"])) else None,
        "is_vegetarian":       not is_nonveg,
        "is_non_vegetarian":   is_nonveg,
        "is_kerala":           kw_match(combined + " " + ing_text, KERALA_KEYWORDS),
        "is_south_indian":     kw_match(combined + " " + ing_text, KERALA_KEYWORDS + SOUTH_INDIAN_KEYWORDS),
        "is_high_protein":     _float(safe(row,"protein_g",0)) >= 15.0,
        "is_high_fiber":       _float(safe(row,"fibre_g",0))   >= 5.0,
        "is_low_calorie":      0 < _float(safe(row,"energy_kcal",0)) < 100,
        "is_low_sodium":       0 < _float(safe(row,"sodium_mg",0)) < 140,
        "is_low_fat":          0 < _float(safe(row,"fat_g",0)) < 5,
        "is_diabetes_friendly": kw_match(combined + " " + ing_text, DIABETES_KEYWORDS),
        "ingredient_count":    len(ings),
        "source":              "INDB",
        "data_quality":        "validated_recipe",
    }

def build_summary(row, meta, ings):
    name = meta["recipe_name"]; code = meta["recipe_code"]
    sv_unit = meta["serving_unit"]; sv_no = meta["no_of_servings"]; sv_sz = meta["serving_size"]
    parts = []
    for c,l,u in [("energy_kcal","kcal energy","kcal"),("protein_g","protein","g"),
                   ("fat_g","fat","g"),("carb_g","carbohydrates","g"),
                   ("fibre_g","dietary fibre","g"),("freesugar_g","free sugars","g")]:
        v = fmt(safe(row,c))
        if v: parts.append(f"{v}{u} {l}" if u in ("kcal",) else f"{v}{u} {l}")
    micro = []
    for c,l,u in [("calcium_mg","calcium","mg"),("iron_mg","iron","mg"),
                   ("vitc_mg","vitamin C","mg"),("sodium_mg","sodium","mg"),
                   ("carotenoids_ug","carotenoids","µg")]:
        v = safe(row,c)
        if v and float(v)>0: micro.append(f"{l} {fmt(v)} {u}")
    flags = []
    if meta["is_vegetarian"]:       flags.append("vegetarian")
    if meta["is_non_vegetarian"]:   flags.append("non-vegetarian")
    if meta["is_kerala"]:           flags.append("Kerala cuisine")
    elif meta["is_south_indian"]:   flags.append("South Indian cuisine")
    if meta["is_high_protein"]:     flags.append("high-protein (≥15g/100g)")
    if meta["is_high_fiber"]:       flags.append("high-fibre (≥5g/100g)")
    if meta["is_low_calorie"]:      flags.append("low-calorie (<100 kcal/100g)")
    if meta["is_diabetes_friendly"]:flags.append("diabetes-friendly ingredients")
    t = f"{name} (INDB recipe code: {code})\n"
    t += f"Source: {meta['source_label']}\n"
    if parts: t += f"Per 100g edible portion: {', '.join(parts)}.\n"
    if micro: t += f"Notable micronutrients: {', '.join(micro)}.\n"
    if sv_unit:
        t += f"Serving unit: {sv_unit}"
        if sv_no: t += f" (yields {int(sv_no)} serving(s))"
        t += ".\n"
    if ings:
        top = [i['name'].split(',')[0].strip().title() for i in ings[:8]]
        if len(ings)>8: top.append(f"+ {len(ings)-8} more")
        t += "Key ingredients: " + ", ".join(top) + ".\n"
    if flags: t += f"Dietary profile: {';'.join(flags)}.\n"
    if meta["recipe_url"]: t += f"Reference: {meta['recipe_url']}\n"
    return t

def build_macros(row, name):
    lines = []
    for c,l,u in [("energy_kj","Energy","kJ/100g"),("energy_kcal","Energy","kcal/100g"),
                   ("carb_g","Carbohydrates","g/100g"),("protein_g","Protein","g/100g"),
                   ("fat_g","Total Fat","g/100g"),("freesugar_g","Free Sugars","g/100g"),
                   ("fibre_g","Dietary Fibre","g/100g"),("sfa_mg","Saturated Fat","mg/100g"),
                   ("mufa_mg","Monounsaturated Fat","mg/100g"),("pufa_mg","Polyunsaturated Fat","mg/100g"),
                   ("cholesterol_mg","Cholesterol","mg/100g")]:
        v=fmt(safe(row,c))
        if v: lines.append(f"  {l}: {v} {u}")
    if not lines: return None
    return f"{name} — Macronutrients\n(per 100g | Source: INDB)\n" + "\n".join(lines)

def build_vitamins(row, name):
    lines = []
    for c,l,u in [("vitc_mg","Vitamin C","mg/100g"),("vita_ug","Vitamin A","µg/100g"),
                   ("vitd2_ug","Vitamin D2","µg/100g"),("vitd3_ug","Vitamin D3","µg/100g"),
                   ("vite_mg","Vitamin E","mg/100g"),("vitk1_ug","Vitamin K1","µg/100g"),
                   ("vitk2_ug","Vitamin K2","µg/100g"),("vitb1_mg","Thiamine (B1)","mg/100g"),
                   ("vitb2_mg","Riboflavin (B2)","mg/100g"),("vitb3_mg","Niacin (B3)","mg/100g"),
                   ("vitb5_mg","Pantothenic Acid (B5)","mg/100g"),("vitb6_mg","Vitamin B6","mg/100g"),
                   ("vitb7_ug","Biotin (B7)","µg/100g"),("folate_ug","Folate (B9)","µg/100g"),
                   ("vitb9_ug","Folic Acid","µg/100g"),("carotenoids_ug","Total Carotenoids","µg/100g")]:
        v=safe(row,c)
        if v and float(v)>0: lines.append(f"  {l}: {fmt(v)} {u}")
    if not lines: return None
    return f"{name} — Vitamins\n(per 100g | Source: INDB)\n" + "\n".join(lines)

def build_minerals(row, name):
    lines = []
    for c,l,u in [("calcium_mg","Calcium (Ca)","mg/100g"),("phosphorus_mg","Phosphorus (P)","mg/100g"),
                   ("magnesium_mg","Magnesium (Mg)","mg/100g"),("sodium_mg","Sodium (Na)","mg/100g"),
                   ("potassium_mg","Potassium (K)","mg/100g"),("iron_mg","Iron (Fe)","mg/100g"),
                   ("copper_mg","Copper (Cu)","mg/100g"),("selenium_ug","Selenium (Se)","µg/100g"),
                   ("chromium_mg","Chromium (Cr)","mg/100g"),("manganese_mg","Manganese (Mn)","mg/100g"),
                   ("molybdenum_mg","Molybdenum (Mo)","mg/100g"),("zinc_mg","Zinc (Zn)","mg/100g")]:
        v=safe(row,c)
        if v and float(v)>0: lines.append(f"  {l}: {fmt(v)} {u}")
    if not lines: return None
    return f"{name} — Minerals\n(per 100g | Source: INDB)\n" + "\n".join(lines)

def build_serving(row, meta, name):
    sv_unit = meta["serving_unit"]
    if not sv_unit: return None
    lines = [f"  Serving unit: {sv_unit}"]
    for c,l,u in [("unit_serving_energy_kcal","Energy","kcal/serving"),
                   ("unit_serving_protein_g","Protein","g/serving"),
                   ("unit_serving_fat_g","Fat","g/serving"),
                   ("unit_serving_carb_g","Carbohydrates","g/serving"),
                   ("unit_serving_fibre_g","Dietary Fibre","g/serving"),
                   ("unit_serving_freesugar_g","Free Sugars","g/serving"),
                   ("unit_serving_calcium_mg","Calcium","mg/serving"),
                   ("unit_serving_iron_mg","Iron","mg/serving"),
                   ("unit_serving_sodium_mg","Sodium","mg/serving"),
                   ("unit_serving_vitc_mg","Vitamin C","mg/serving"),
                   ("unit_serving_folate_ug","Folate","µg/serving"),
                   ("unit_serving_carotenoids_ug","Carotenoids","µg/serving")]:
        v=safe(row,c)
        if v and float(v)>0: lines.append(f"  {l}: {fmt(v)} {u}")
    if len(lines)<2: return None
    return f"{name} — Per Serving Nutrition ({sv_unit})\n(Source: INDB)\n" + "\n".join(lines)

def build_ingredients(ings, name, code):
    if not ings: return None
    lines = [f"  {i['name']} — {fmt(i['amount'])} {i['unit']}" for i in ings if str(i['name']).lower() not in ("nan","")]
    if not lines: return None
    return (f"{name} (recipe code: {code}) — Full Ingredient List\n"
            f"(Source: INDB | {len(lines)} ingredients)\n" + "\n".join(lines))

# ── Main ──────────────────────────────────────────────────────────────────────
def preprocess():
    print("\n" + "="*60)
    print("  SETNF — INDB Preprocessing Pipeline")
    print("="*60)

    for f in [DATA_DIR/"INDB.xlsx", DATA_DIR/"recipes.xlsx",
              DATA_DIR/"recipes_names.xlsx", DATA_DIR/"recipes_servingsize.xlsx",
              DATA_DIR/"recipe_links.xlsx"]:
        if not f.exists():
            print(f"  ERROR: {f.name} not found in {DATA_DIR}")
            sys.exit(1)

    print("\n[1/4] Loading XLSX files...")
    indb        = pd.read_excel(DATA_DIR/"INDB.xlsx")
    recipes     = pd.read_excel(DATA_DIR/"recipes.xlsx")
    rec_serving = pd.read_excel(DATA_DIR/"recipes_servingsize.xlsx")
    rec_links   = pd.read_excel(DATA_DIR/"recipe_links.xlsx")
    print(f"  INDB        : {len(indb)} recipes")
    print(f"  recipes     : {len(recipes)} ingredient rows")

    print("\n[2/4] Building lookup tables...")
    ing_map = defaultdict(list)
    for _, r in recipes.iterrows():
        code = str(r["recipe_code"]).strip()
        name = str(r.get("food_name","")).strip()
        if name and name.lower() not in ("nan",""):
            ing_map[code].append({"name": name,
                                   "amount": r.get("amount",""),
                                   "unit":   str(r.get("unit","")).strip(),
                                   "food_code": str(r.get("food_code","")).strip()})
    srv_map = {}
    for _, r in rec_serving.iterrows():
        code = str(r["recipe_code"]).strip()
        srv_map[code] = {"no_servings": r.get("no_of_servings"),
                          "size": r.get("size_of_servings"),
                          "unit": str(r.get("servings_unit","")).strip()}
    link_map = {}
    for _, r in rec_links.iterrows():
        code = str(r.get("Food Code","")).strip()
        link_map[code] = str(r.get("Link","")).strip()

    print("\n[3/4] Building RAG chunks...")
    chunks = []
    stats  = {k:0 for k in ["summary","macros","vitamins","minerals","serving_nutrition","ingredients","skipped"]}
    kerala=south=veg=nonveg=0

    for _, row in indb.iterrows():
        code = str(row["food_code"]).strip()
        name = str(row["food_name"]).strip()
        if not name or name.lower()=="nan": stats["skipped"]+=1; continue
        d  = row.to_dict()
        ings = ing_map.get(code,[])
        meta = build_meta(d, ings, srv_map, link_map)
        if meta["is_kerala"]:       kerala += 1
        if meta["is_south_indian"]: south  += 1
        if meta["is_vegetarian"]:   veg    += 1
        else:                       nonveg += 1
        base = f"INDB_{code}"
        for ctype, builder, bargs in [
            ("summary",          build_summary,     (d, meta, ings)),
            ("macros",           build_macros,      (d, name)),
            ("vitamins",         build_vitamins,    (d, name)),
            ("minerals",         build_minerals,    (d, name)),
            ("serving_nutrition",build_serving,     (d, meta, name)),
            ("ingredients",      build_ingredients, (ings, name, code)),
        ]:
            t = builder(*bargs)
            if t:
                chunks.append({"id": f"{base}_{ctype}", "text": t,
                               "chunk_type": ctype,
                               "metadata": {**meta, "chunk_type": ctype}})
                if ctype in stats: stats[ctype]+=1

    print("\n[4/4] Saving to JSON...")
    output = {
        "source":              "Indian Nutrient Databank (INDB)",
        "authority":           "Art & Science of Cooking | Basic Food Preparation | Open Source Recipes",
        "total_recipes":       len(indb),
        "total_chunks":        len(chunks),
        "kerala_recipes":      kerala,
        "south_indian_recipes":south,
        "vegetarian_recipes":  veg,
        "non_veg_recipes":     nonveg,
        "stats":               stats,
        "chunks":              chunks,
    }
    OUT_FILE.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "="*60)
    print("  INDB Preprocessing Complete")
    print("="*60)
    print(f"  Total recipes : {len(indb)}")
    print(f"  Total chunks  : {len(chunks)}")
    print(f"  Kerala recipes: {kerala}")
    print(f"  South Indian  : {south}")
    print(f"  Vegetarian    : {veg}  |  Non-veg: {nonveg}")
    print(f"  Output file   : {OUT_FILE}")
    for k,v in sorted(stats.items()): print(f"  {k:<25}: {v}")

if __name__ == "__main__":
    preprocess()
