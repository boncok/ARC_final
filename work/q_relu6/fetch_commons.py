# -*- coding: utf-8 -*-
"""Fetch real photos from Wikimedia Commons for given queries (thumb 800px)."""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/webdata/commons")
API = "https://commons.wikimedia.org/w/api.php"
HDR = {"User-Agent": "edge-ai-challenge-local/1.0 (training data collection)"}


def fetch(query, limit=40):
    q = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}", "gsrnamespace": "6", "gsrlimit": str(limit),
        "prop": "imageinfo", "iiprop": "url|size|mime", "iiurlwidth": "800",
    }
    url = API + "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    pages = (d.get("query") or {}).get("pages", {})
    out = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        u = ii.get("thumburl") or ii.get("url")
        path = u.split("?")[0].lower() if u else ""
        if not u or not path.endswith((".jpg", ".jpeg", ".png")):
            continue
        out.append((p.get("title", ""), u))
    return out


def main():
    queries = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    for qi, query in enumerate(queries):
        slug = "".join(c if c.isalnum() else "_" for c in query)[:40]
        d = OUT / slug
        d.mkdir(parents=True, exist_ok=True)
        try:
            items = fetch(query)
        except Exception as e:
            print(f"[{query}] API error {e}")
            continue
        n = 0
        for title, u in items:
            name = f"c{qi:02d}_{n:03d}.jpg"
            dst = d / name
            if dst.exists():
                n += 1
                continue
            try:
                req = urllib.request.Request(u, headers=HDR)
                with urllib.request.urlopen(req, timeout=45) as r, open(dst, "wb") as f:
                    f.write(r.read())
                n += 1
            except Exception as e:
                print(f"  skip {title[:50]}: {e}")
            time.sleep(0.15)
        print(f"[{query}] {n}/{len(items)} -> {d}")


if __name__ == "__main__":
    main()
