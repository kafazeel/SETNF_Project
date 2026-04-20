# download_corpus.py
import urllib.request, zipfile, os
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SETNF-downloader/1.0)"}

SOURCES = [
    # ── IFCT 2017 (correct branch = main) ─────────────────────────
    {
        "name": "IFCT 2017 Compositions CSV (542 foods × 151 nutrients)",
        "url":  "https://raw.githubusercontent.com/ifct2017/compositions/main/index.csv",
        "dest": "data/corpus/ifct/ifct2017_compositions.csv",
    },
    {
        "name": "IFCT 2017 Food Codes CSV",
        "url":  "https://raw.githubusercontent.com/ifct2017/codes/main/index.csv",
        "dest": "data/corpus/ifct/ifct2017_codes.csv",
    },
    {
        "name": "IFCT 2017 Columns/Nutrients CSV",
        "url":  "https://raw.githubusercontent.com/ifct2017/columns/main/index.csv",
        "dest": "data/corpus/ifct/ifct2017_columns.csv",
    },
    {
        "name": "IFCT 2017 Food Groups CSV",
        "url":  "https://raw.githubusercontent.com/ifct2017/groups/main/index.csv",
        "dest": "data/corpus/ifct/ifct2017_groups.csv",
    },
    {
        "name": "IFCT 2017 Intakes/RDA CSV",
        "url":  "https://raw.githubusercontent.com/ifct2017/intakes/main/index.csv",
        "dest": "data/corpus/ifct/ifct2017_intakes.csv",
    },
    # ── IFCT 2017 Official PDF ─────────────────────────────────────
    {
        "name": "IFCT 2017 Official PDF (NIN/ICMR)",
        "url":  "https://www.nin.res.in/ebooks/IFCT2017.pdf",
        "dest": "data/corpus/ifct/IFCT2017.pdf",
    },
    # ── USDA SR Legacy ─────────────────────────────────────────────
    {
        "name": "USDA SR Legacy ZIP (~55 MB)",
        "url":  "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2021-10-28.zip",
        "dest": "data/corpus/usda/usda_sr_legacy.zip",
        "unzip_to": "data/corpus/usda/",
    },
]

def download_file(name, url, dest, unzip_to=None):
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"  URL : {url}")
    print(f"  → {dest}")
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done  = 0
            while chunk := r.read(65536):
                f.write(chunk)
                done += len(chunk)
                if total:
                    bar = int(done / total * 40)
                    print(f"\r  [{'█'*bar}{'░'*(40-bar)}] {done//1024:,} / {total//1024:,} KB", end="")
        print(f"\n  ✓ Saved ({os.path.getsize(dest)//1024:,} KB)")

        if unzip_to:
            print(f"  Extracting...")
            with zipfile.ZipFile(dest, "r") as z:
                z.extractall(unzip_to)
            os.remove(dest)
            print(f"  ✓ Extracted to {unzip_to}")

        return True
    except Exception as e:
        print(f"\n  ✗ FAILED: {e}")
        return False

# ── Run all downloads ──────────────────────────────────────────────
results = []
for s in SOURCES:
    ok = download_file(s["name"], s["url"], s["dest"], s.get("unzip_to"))
    results.append((s["name"], "✓" if ok else "✗"))

# ── Summary ───────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("DOWNLOAD SUMMARY")
print(f"{'='*60}")
for name, status in results:
    print(f"  {status}  {name}")

print(f"\nCorpus directory:")
for folder in sorted(Path("data/corpus").iterdir()):
    if folder.is_dir():
        files = [f for f in folder.rglob("*") if f.is_file()]
        total_mb = sum(f.stat().st_size for f in files) / 1_048_576
        print(f"  📁 {folder.name}/  ({len(files)} files, {total_mb:.1f} MB)")