"""Download the newest NIH MedlinePlus health topics and save them as data/nih_pages.json.
Run from the repo root: python scripts/get_nih_pages.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from medbot.nih import download_topics, parse_topics  # noqa: E402

day, pages = parse_topics(download_topics())
if len(pages) < 800:                                   # the file normally has about 1,000 English topics
    sys.exit(f"only {len(pages)} pages, something is wrong: keeping the old file")
out = ROOT / "data" / "nih_pages.json"
out.write_text(json.dumps({"date": day, "source": "https://medlineplus.gov/xml.html", "pages": pages}, ensure_ascii=False, indent=0))
print(f"{len(pages)} pages from {day}, {sum(len(p['text'].split()) for p in pages):,} words, {out.stat().st_size / 1e6:.1f} MB")
