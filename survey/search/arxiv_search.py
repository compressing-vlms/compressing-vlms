#!/usr/bin/env python3
"""Systematic arXiv search for the survey: one query per compression family.

Each query pairs a block of modality terms (abstract) with the family's terms (title), over
submissions from 2023-01-01 to the search date. Records are written once per paper to
records.csv, with every family whose query returned them, and the per-query counts to counts.csv.

    python3 survey/search/arxiv_search.py [--until YYYYMMDD]

Standard library only. arXiv asks for three seconds between requests.
"""
import argparse
import csv
import datetime as dt
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "http://export.arxiv.org/api/query?"
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom",
        "o": "http://a9.com/-/spec/opensearch/1.1/"}

MODALITY = ["vision-language", "vision language", "visual language", "multimodal large language",
            "multi-modal large language", "multimodal LLM", "multimodal LLMs", "MLLM", "MLLMs",
            "VLM", "VLMs", "LVLM", "LVLMs", "large multimodal model", "large multimodal models",
            "video large language", "video LLM", "video LLMs", "audio-visual large language"]

FAMILY = {
    "quantization": ["quantization", "quantized", "quantizing", "quantize", "low-bit", "1-bit", "bit-width",
                     "ternary", "binarization", "low-precision"],
    "low-rank": ["low-rank", "low rank", "SVD", "singular value", "factorization", "decomposition", "tensor train",
                 "Tucker"],
    "pruning": ["pruning", "prune", "pruned", "sparsity", "sparse", "sparsification", "layer skipping", "lottery"],
    "token": ["token pruning", "token reduction", "token compression", "token merging", "token", "tokens"],
    "kv-cache": ["KV cache", "KV caches", "KV-cache", "KVCache", "key-value cache", "KV", "cache"],
    "distillation": ["distillation", "distilling", "distilled", "distill"],
    "general": ["compression", "compressing", "compressed", "compress", "efficient inference", "acceleration",
                "accelerating", "lightweight", "on-device", "edge"],
}


def clause(field, terms):
    return "(" + " OR ".join(f'{field}:"{t}"' for t in terms) + ")"


def fetch(query, start, size):
    url = API + urllib.parse.urlencode({"search_query": query, "start": start, "max_results": size,
                                        "sortBy": "submittedDate", "sortOrder": "ascending"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                root = ET.fromstring(r.read())
            total = int(root.findtext("o:totalResults", namespaces=ATOM))
            entries = root.findall("a:entry", ATOM)
            if entries or start >= total:
                return total, entries
        except Exception as e:  # noqa: BLE001  (the API times out and returns empty pages under load)
            print("   retry:", type(e).__name__, e)
        time.sleep(6 + 6 * attempt)
    raise SystemExit(f"arXiv did not answer: {url}")


def record(e):
    def t(tag):
        return " ".join((e.findtext(tag, default="", namespaces=ATOM) or "").split())
    full = t("a:id").rsplit("/abs/", 1)[-1]
    return {"id": re.sub(r"v\d+$", "", full), "version": full[len(re.sub(r"v\d+$", "", full)):],
            "published": t("a:published")[:10], "updated": t("a:updated")[:10], "title": t("a:title"),
            "authors": "; ".join(a.findtext("a:name", namespaces=ATOM) for a in e.findall("a:author", ATOM)),
            "comment": t("x:comment"), "journal_ref": t("x:journal_ref"), "doi": t("x:doi"),
            "primary": e.find("x:primary_category", ATOM).get("term"), "abstract": t("a:summary")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default=dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--page", type=int, default=200)
    args = ap.parse_args()
    papers, counts = {}, []
    for fam, terms in FAMILY.items():
        q = (f"{clause('abs', MODALITY)} AND {clause('ti', terms)} "
             f"AND submittedDate:[202301010000 TO {args.until}2359]")
        start, total, got = 0, None, 0
        while total is None or start < total:
            total, entries = fetch(q, start, args.page)
            for e in entries:
                r = record(e)
                papers.setdefault(r["id"], {**r, "families": set()})["families"].add(fam)
                got += 1
            start += args.page
            time.sleep(3.5)
        counts.append({"family": fam, "records": total, "fetched": got, "until": args.until})
        print(f"{fam:14s} total {total:5d}  fetched {got:5d}", flush=True)
    rows = sorted(papers.values(), key=lambda r: r["published"])
    for r in rows:
        r["families"] = "|".join(sorted(r["families"]))
    with open(HERE / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(counts[0]))
        w.writeheader()
        w.writerows(counts)
    print("unique papers:", len(rows))


if __name__ == "__main__":
    main()
