#!/usr/bin/env python3
"""
IFCT 2017 RAG Preprocessor
============================
Reads:
  data/corpus/ifct/ifct2017_compositions.csv   (542 foods x 356 columns)
  data/corpus/ifct/index.csv                   (column code -> human name)

Writes:
  data/processed/ifct2017_chunks.json

Chunk strategy (7 types per food = up to 3,794 total chunks):
  1. summary      -- identity + key macros + dietary flags
  2. macros       -- energy, protein, fat, carbs, fibre, sugars
  3. vitamins     -- all 19 vitamins (non-zero only)
  4. minerals     -- all 15 minerals (non-zero only)
  5. amino_acids  -- 18 amino acids (non-zero only)
  6. fatty_acids  -- 14 fatty acid types (non-zero only)
  7. bioactives   -- polyphenols, carotenoids, phytosterols, anti-nutrients

Usage:
  conda activate setnf
  python experiments/preprocess_ifct.py
"""

import json
from pathlib import Path
import pandas as pd

BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / "data" / "corpus" / "ifct"
OUT_DIR   = BASE_DIR / "data" / "processed"
COMP_CSV  = DATA_DIR / "ifct2017_compositions.csv"
INDEX_CSV = DATA_DIR / "index.csv"
OUT_FILE  = OUT_DIR  / "ifct2017_chunks.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)

NUTRIENT_GROUPS = {
    "macros": {
        "label": "Macronutrients & Proximate Composition",
        "cols": {
            "enerc":    ("Energy",                   "kcal/100g"),
            "water":    ("Moisture",                 "g/100g"),
            "protcnt":  ("Protein",                  "g/100g"),
            "fatce":    ("Total Fat",                "g/100g"),
            "choavldf": ("Carbohydrate",             "g/100g"),
            "fibtg":    ("Total Dietary Fiber",      "g/100g"),
            "fibsol":   ("Soluble Fiber",            "g/100g"),
            "fibins":   ("Insoluble Fiber",          "g/100g"),
            "ash":      ("Ash (Mineral Residue)",    "g/100g"),
            "fasat":    ("Saturated Fat",            "g/100g"),
            "fams":     ("Monounsaturated Fat",      "g/100g"),
            "fapu":     ("Polyunsaturated Fat",      "g/100g"),
            "cholc":    ("Cholesterol",              "mg/100g"),
            "starch":   ("Starch",                   "g/100g"),
            "fsugar":   ("Free Sugars",              "g/100g"),
            "sucs":     ("Sucrose",                  "g/100g"),
            "frus":     ("Fructose",                 "g/100g"),
            "glus":     ("Glucose",                  "g/100g"),
        }
    },
    "vitamins": {
        "label": "Vitamins",
        "cols": {
            "vitc":   ("Vitamin C (Ascorbic Acid)",   "mg/100g"),
            "retol":  ("Retinol (Vitamin A1)",         "µg/100g"),
            "chocal": ("Cholecalciferol (Vit D3)",     "µg/100g"),
            "ergcal": ("Ergocalciferol (Vit D2)",      "µg/100g"),
            "vite":   ("Vitamin E (α-Tocoph. eq.)",    "mg/100g"),
            "tocpha": ("α-Tocopherol",                 "mg/100g"),
            "tocphg": ("γ-Tocopherol",                 "mg/100g"),
            "toctra": ("α-Tocotrienol",                "mg/100g"),
            "toctrg": ("γ-Tocotrienol",                "mg/100g"),
            "vitk1":  ("Vitamin K1 (Phylloquinone)",   "µg/100g"),
            "vitk2":  ("Vitamin K2 (Menaquinone)",     "µg/100g"),
            "thia":   ("Thiamine (B1)",                "mg/100g"),
            "ribf":   ("Riboflavin (B2)",              "mg/100g"),
            "nia":    ("Niacin (B3)",                  "mg/100g"),
            "pantac": ("Pantothenic Acid (B5)",        "mg/100g"),
            "vitb6c": ("Vitamin B6",                   "mg/100g"),
            "biot":   ("Biotin (B7)",                  "µg/100g"),
            "folsum": ("Folate (B9)",                  "µg/100g"),
            "doh25":  ("25-OH-Vitamin D3",             "µg/100g"),
        }
    },
    "minerals": {
        "label": "Minerals",
        "cols": {
            "ca":  ("Calcium (Ca)",    "mg/100g"),
            "fe":  ("Iron (Fe)",       "mg/100g"),
            "mg":  ("Magnesium (Mg)", "mg/100g"),
            "p":   ("Phosphorus (P)", "mg/100g"),
            "k":   ("Potassium (K)",  "mg/100g"),
            "na":  ("Sodium (Na)",    "mg/100g"),
            "zn":  ("Zinc (Zn)",      "mg/100g"),
            "cu":  ("Copper (Cu)",    "mg/100g"),
            "mn":  ("Manganese (Mn)","mg/100g"),
            "se":  ("Selenium (Se)", "µg/100g"),
            "cr":  ("Chromium (Cr)", "µg/100g"),
            "mo":  ("Molybdenum (Mo)","µg/100g"),
            "co":  ("Cobalt (Co)",   "µg/100g"),
            "ni":  ("Nickel (Ni)",   "µg/100g"),
            "al":  ("Aluminium (Al)","mg/100g"),
        }
    },
    "amino_acids": {
        "label": "Amino Acid Profile",
        "cols": {
            "ile": ("Isoleucine (essential)",  "g/100g protein"),
            "leu": ("Leucine (essential)",     "g/100g protein"),
            "lys": ("Lysine (essential)",      "g/100g protein"),
            "met": ("Methionine (essential)",  "g/100g protein"),
            "phe": ("Phenylalanine (essential)","g/100g protein"),
            "thr": ("Threonine (essential)",   "g/100g protein"),
            "trp": ("Tryptophan (essential)",  "g/100g protein"),
            "val": ("Valine (essential)",      "g/100g protein"),
            "his": ("Histidine",               "g/100g protein"),
            "cys": ("Cysteine",                "g/100g protein"),
            "tyr": ("Tyrosine",                "g/100g protein"),
            "ala": ("Alanine",                 "g/100g protein"),
            "arg": ("Arginine",                "g/100g protein"),
            "asp": ("Aspartic Acid",           "g/100g protein"),
            "glu": ("Glutamic Acid",           "g/100g protein"),
            "gly": ("Glycine",                 "g/100g protein"),
            "pro": ("Proline",                 "g/100g protein"),
            "ser": ("Serine",                  "g/100g protein"),
        }
    },
    "fatty_acids": {
        "label": "Fatty Acid Profile",
        "cols": {
            "f18d1cn9": ("Oleic Acid C18:1n9 (Omega-9)",          "g/100g fat"),
            "f18d2cn6": ("Linoleic Acid C18:2n6 (Omega-6)",       "g/100g fat"),
            "f18d3n3":  ("α-Linolenic Acid C18:3n3 (ALA Ω-3)",   "g/100g fat"),
            "f20d5n3":  ("EPA C20:5n3 (Omega-3)",                 "g/100g fat"),
            "f22d6n3":  ("DHA C22:6n3 (Omega-3)",                "g/100g fat"),
            "f16d0":    ("Palmitic Acid C16:0 (saturated)",       "g/100g fat"),
            "f18d0":    ("Stearic Acid C18:0 (saturated)",        "g/100g fat"),
            "f12d0":    ("Lauric Acid C12:0 (MCFA)",              "g/100g fat"),
            "f14d0":    ("Myristic Acid C14:0",                   "g/100g fat"),
            "f20d4n6":  ("Arachidonic Acid C20:4n6",              "g/100g fat"),
            "f8d0":     ("Caprylic Acid C8:0 (MCFA)",             "g/100g fat"),
            "f10d0":    ("Capric Acid C10:0 (MCFA)",              "g/100g fat"),
            "f4d0":     ("Butyric Acid C4:0",                     "g/100g fat"),
            "f16d1cn7": ("Palmitoleic Acid C16:1n7",              "g/100g fat"),
        }
    },
    "bioactives": {
        "label": "Bioactive Compounds (Phytochemicals, Carotenoids, Anti-nutrients)",
        "cols": {
            "cartb":   ("β-Carotene (Provitamin A)",              "µg/100g"),
            "carta":   ("α-Carotene",                             "µg/100g"),
            "cartoid": ("Total Carotenoids",                      "µg/100g"),
            "lutn":    ("Lutein",                                 "µg/100g"),
            "lycpn":   ("Lycopene",                               "µg/100g"),
            "zea":     ("Zeaxanthin",                             "µg/100g"),
            "crypxb":  ("β-Cryptoxanthin",                        "µg/100g"),
            "polyph":  ("Total Polyphenols",                      "mg/100g"),
            "querce":  ("Quercetin (flavonol)",                   "mg/100g"),
            "kaemf":   ("Kaempferol (flavonol)",                  "mg/100g"),
            "luteol":  ("Luteolin (flavone)",                     "mg/100g"),
            "apigen":  ("Apigenin (flavone)",                     "mg/100g"),
            "caffac":  ("Caffeic Acid (phenolic)",                "mg/100g"),
            "ferac":   ("Ferulic Acid (phenolic)",                "mg/100g"),
            "chlrac":  ("Chlorogenic Acid",                       "mg/100g"),
            "gallac":  ("Gallic Acid",                            "mg/100g"),
            "gnstein": ("Genistein (isoflavone)",                 "mg/100g"),
            "daidzn":  ("Daidzein (isoflavone)",                  "mg/100g"),
            "rsvrtol": ("Resveratrol (stilbenoid)",               "mg/100g"),
            "epicatec":("(-)-Epicatechin (flavan-3-ol)",          "mg/100g"),
            "catec":   ("(+)-Catechin (flavan-3-ol)",            "mg/100g"),
            "camt":    ("Campesterol (phytosterol)",              "mg/100g"),
            "stgstr":  ("Stigmasterol (phytosterol)",             "mg/100g"),
            "stostrb": ("β-Sitosterol (phytosterol)",             "mg/100g"),
            "phytac":  ("Phytic Acid (anti-nutrient — binds minerals)","mg/100g"),
            "sapon":   ("Saponins (anti-nutrient)",               "mg/100g"),
            "oxalt":   ("Total Oxalates (anti-nutrient)",         "mg/100g"),
            "citac":   ("Citric Acid",                            "mg/100g"),
            "malac":   ("Malic Acid",                             "mg/100g"),
            "rafs":    ("Raffinose (oligosaccharide — flatulence factor)","mg/100g"),
            "stas":    ("Stachyose (oligosaccharide)",            "mg/100g"),
        }
    },
}

KERALA_KEYWORDS = [
    "matta","pathiri","appam","puttu","idiyappam","karimeen","kerala",
    "nendran","tapioca","cassava","kappa","coconut","drumstick","yam",
    "bitter gourd","snake gourd","ash gourd","jackfruit","moringa",
    "colocasia","elephant yam","taro","banana","raw banana","poovam",
    "montham","robusta","toddy",
]
SOUTH_INDIAN_KEYWORDS = [
    "idli","dosa","vada","uttapam","pongal","rasam","sambar","ragi",
    "urad","toor","fenugreek","turmeric","mustard","cumin","tamarind",
]
DIABETES_KEYWORDS = [
    "bitter gourd","fenugreek","ragi","amla","turmeric","drumstick",
    "ash gourd","cucumber","spinach","brinjal",
]

def safe_val(row, col):
    if col not in row.index: return None
    v = row[col]
    return float(v) if pd.notna(v) and v != 0 else None

def fmt(v, d=2):
    if v is None: return None
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    return s or "0"

def kw_match(text, kws):
    t = str(text).lower()
    return any(k in t for k in kws)

def build_meta(row):
    name = str(row["name"]).strip()
    scie = str(row.get("scie","")).strip()
    combined = f"{name} {scie}".lower()
    protein = safe_val(row,"protcnt") or 0
    fiber   = safe_val(row,"fibtg")   or 0
    calcium = safe_val(row,"ca")      or 0
    energy  = safe_val(row,"enerc")   or 0
    fat     = safe_val(row,"fatce")   or 0
    return {
        "food_code":            row["code"],
        "food_name":            name,
        "scientific_name":      scie if scie not in ("","nan") else "",
        "regions":              int(row["regn"]) if pd.notna(row.get("regn")) else 0,
        "is_kerala":            kw_match(combined, KERALA_KEYWORDS),
        "is_south_indian":      kw_match(combined, KERALA_KEYWORDS + SOUTH_INDIAN_KEYWORDS),
        "is_diabetes_friendly": kw_match(combined, DIABETES_KEYWORDS),
        "is_high_protein":      protein >= 15.0,
        "is_high_fiber":        fiber   >= 5.0,
        "is_high_calcium":      calcium >= 200.0,
        "is_low_fat":           0 < fat < 3,
        "is_low_energy":        0 < energy < 200,
        "source":               "IFCT2017",
        "data_quality":         "verified_icmr",
    }

def build_summary(row, meta):
    name = meta["food_name"]
    scie = meta["scientific_name"]
    code = meta["food_code"]
    regn = meta["regions"]
    macro_parts = []
    for k, label, u in [
        ("enerc","energy","kcal"), ("protcnt","protein","g"),
        ("fatce","fat","g"), ("choavldf","carbohydrates","g"),
        ("fibtg","dietary fibre","g"), ("water","moisture","g"),
    ]:
        v = fmt(safe_val(row, k))
        if v: macro_parts.append(f"{v}{u} {label}")
    micro_parts = []
    for k, label, u in [
        ("ca","calcium","mg"), ("fe","iron","mg"),
        ("vitc","vitamin C","mg"), ("cartb","β-carotene","µg"),
        ("folsum","folate","µg"), ("zn","zinc","mg"),
    ]:
        v = fmt(safe_val(row, k))
        if v: micro_parts.append(f"{label} {v} {u}")
    flags = []
    if meta["is_kerala"]:            flags.append("traditional Kerala food")
    if meta["is_south_indian"] and not meta["is_kerala"]: flags.append("South Indian cuisine")
    if meta["is_high_protein"]:      flags.append("high-protein food (≥15g/100g)")
    if meta["is_high_fiber"]:        flags.append("high-fibre food (≥5g/100g)")
    if meta["is_high_calcium"]:      flags.append("high-calcium food (≥200mg/100g)")
    if meta["is_low_fat"]:           flags.append("low-fat food (<3g/100g)")
    if meta["is_diabetes_friendly"]: flags.append("noted for diabetes management")
    title = f"{name} (IFCT 2017 code: {code}"
    if scie: title += f" | Scientific name: {scie}"
    title += f" | Validated across {regn} Indian region(s))"
    text  = title + "\n"
    text += "Per 100g edible portion: " + ", ".join(macro_parts) + ".\n"
    if micro_parts: text += "Notable micronutrients: " + ", ".join(micro_parts) + ".\n"
    if flags:       text += "Dietary profile: " + "; ".join(flags) + ".\n"
    text += "Source: Indian Food Composition Tables 2017 (ICMR-NIN, Hyderabad, India)."
    return text

def build_group_chunk(row, gdef, name):
    lines = []
    for col, (label, unit) in gdef["cols"].items():
        v = safe_val(row, col)
        if v is not None:
            lines.append(f"  {label}: {fmt(v)} {unit}")
    if not lines: return None
    return (f"{name} — {gdef['label']}\n"
            f"(per 100g edible portion | Source: ICMR IFCT 2017)\n"
            + "\n".join(lines))

def preprocess():
    print("Loading data...")
    comp = pd.read_csv(COMP_CSV, encoding="utf-8-sig")
    print(f"  {len(comp)} foods x {len(comp.columns)} columns")
    chunks = []
    stats  = {g: 0 for g in list(NUTRIENT_GROUPS.keys()) + ["summary","skipped"]}
    kerala_count = south_count = 0
    for _, row in comp.iterrows():
        name = str(row["name"]).strip()
        if not name or name.lower() == "nan":
            stats["skipped"] += 1; continue
        meta = build_meta(row)
        if meta["is_kerala"]:       kerala_count += 1
        if meta["is_south_indian"]: south_count  += 1
        base = f"IFCT_{meta['food_code']}"
        chunks.append({"id": f"{base}_summary", "text": build_summary(row, meta),
                       "chunk_type": "summary", "metadata": {**meta,"chunk_type":"summary"}})
        stats["summary"] += 1
        for gname, gdef in NUTRIENT_GROUPS.items():
            text = build_group_chunk(row, gdef, name)
            if text:
                chunks.append({"id": f"{base}_{gname}", "text": text,
                               "chunk_type": gname,
                               "metadata": {**meta,"chunk_type":gname,
                                            "nutrient_group":gdef["label"]}})
                stats[gname] += 1
    out = {
        "source": "IFCT 2017 — Indian Food Composition Tables",
        "authority": "National Institute of Nutrition (ICMR), Hyderabad, India",
        "total_foods": len(comp), "total_chunks": len(chunks),
        "kerala_foods": kerala_count, "south_indian_foods": south_count,
        "stats": stats, "chunks": chunks,
    }
    OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ {len(chunks)} chunks written to {OUT_FILE}")
    print(f"  Kerala foods: {kerala_count}  |  South Indian: {south_count}")

if __name__ == "__main__":
    preprocess()
