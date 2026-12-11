#!/usr/bin/env python3
"""Fetch the arXiv HTML of every paper in papers.csv (PDF where there is no HTML) into a local
cache, one request every 15 seconds, the crawl delay arXiv's robots.txt asks for. Papers already
in the cache are skipped, so the script resumes. The cache is not redistributed.

    python3 survey/evidence/fetch_fulltext.py <cache directory>
"""
import csv
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "literature-review-reader/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in csv.DictReader(open(HERE / "papers.csv"))]
    todo = [i for i in ids if not any((cache / f"{i}.{e}").exists() for e in ("html", "pdf"))]
    print(f"{len(ids)} papers, {len(todo)} to fetch", flush=True)
    for n, i in enumerate(todo, 1):
        for kind in ("html", "pdf"):
            try:
                data = get(f"https://arxiv.org/{kind}/{i}")
                ok = len(data) > 60_000 if kind == "html" else data[:4] == b"%PDF"
                if ok:
                    (cache / f"{i}.{kind}").write_bytes(data)
                    print(n, i, kind, len(data), flush=True)
                    break
                print(n, i, kind, "no usable", len(data), flush=True)
            except urllib.error.HTTPError as e:
                print(n, i, kind, "HTTP", e.code, flush=True)
                if e.code == 429:
                    time.sleep(120)
            except Exception as e:  # noqa: BLE001
                print(n, i, kind, type(e).__name__, flush=True)
            time.sleep(15)
        time.sleep(15)


if __name__ == "__main__":
    main()
