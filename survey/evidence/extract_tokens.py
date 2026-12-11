#!/usr/bin/env python3
"""E1: visual-token reduction on LLaVA-1.5-7B at 192, 128 and 64 of its 576 visual tokens, the
setting that most papers share, as each paper's own tables report it. Writes tokens_raw.csv, one row
per reported score: the paper, the method as the paper names it, tokens, benchmark, score.

    python3 survey/evidence/extract_tokens.py <cache directory> [--show <id>]
"""
import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from htmltables import number, read  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = [("GQA", r"^gqa"), ("MMBench", r"^mmb(ench)?(-?en)?(↑)?$"), ("MME", r"^mme(↑)?$"), ("POPE", r"^pope"),
         ("ScienceQA", r"^(sqa|scienceqa)"), ("VQAv2", r"^vqa-?v?2?(↑)?$"), ("TextVQA", r"^(textvqa|tvqa|text-?vqa|vqatext|vqat|tqa)"),
         ("SEED", r"^seed"), ("VizWiz", r"^vizwiz"), ("MMVet", r"^mm-?vet")]
CORE = {"GQA", "MMBench", "MME", "POPE", "ScienceQA", "VQAv2", "TextVQA"}
BUDGETS = (192, 128, 64)


def bench(cell):
    c = re.sub(r"[\s*†‡()%\[\]]", "", cell).lower()
    c = re.sub(r"(img|image|acc|f1|↑|-)+$", "", c)
    return next((n for n, p in BENCH if re.search(p, c)), None)


MODELS = [(True, r"llava[- ]?v?1\.5(?![- ]?13b)(?!\d)"), (False, r"llava[- ]?v?1\.5[- ]?13b"),
          (False, r"llava[- ]?(next|v?1\.6)|qwen|internvl|one-?vision|llava-ov|video-?llava|mini-?gemini|deepseek|cambrian|vila|"
                  r"mobilellama|phi|minicpm|cogvlm|13b|llava-mini|tinyllava")]


def is_llava15(text):
    """True for LLaVA-1.5-7B, False for another model, None when the text names none. The first
    model that the text names decides."""
    t = text.lower()
    hits = [(m.start(), v) for v, p in MODELS for m in re.finditer(p, t)]
    return min(hits)[1] if hits else None


FULL = re.compile(r"^(vanilla|llava|upper bound|original|base(line)?|full|dense|no pruning|w/o pruning)", re.I)
METHODS = re.compile(r"fastv|sparse|drop|zip|prune|merge|tome|dart|hired|trim|ours|random|pool", re.I)


def budget(text):
    """The token count that a section row announces, 576 for the uncompressed model, 'other' for
    another count, or None."""
    t = text.replace(",", "")
    ints = {int(x) for x in re.findall(r"(?<![\d.])(\d{2,4})(?![\d.%])", t)}
    if ints & {192, 128, 64}:
        return next(n for n in (192, 128, 64) if n in ints)
    if re.search(r"upper|vanilla|576|100\s*%", t, re.I) and not ints - {576, 100}:
        return 576
    if any(n >= 100 and n != 576 for n in ints):
        return "other"
    for pct, n in (("66.7", 192), ("77.8", 128), ("88.9", 64), ("33.3", 192), ("22.2", 128), ("11.1", 64)):
        if re.search(rf"(?<![\d.]){pct}\s*%", t):
            return n
    return "other" if re.search(r"(retain|retention|keep|token|prun|reduc)", t, re.I) else None


def rows_of(pid, path):
    out = []
    for k, t in enumerate(read(path)["tables"]):
        g = t["grid"]
        heads = [i for i, r in enumerate(g[:6]) if len({bench(c) for c in r} & CORE) >= 3]
        if not heads:
            continue
        names = [bench(c) for c in g[heads[0]]]
        tokcol = next((j for j, c in enumerate(g[heads[0]])
                       if re.search(r"token|retain|retention|budget|ratio", c, re.I) and names[j] is None), None)
        model = is_llava15(t["caption"] + " " + " ".join(g[0]))
        if model is None and re.search(r"\b576\b", t["caption"] + " ".join(c for r in g for c in r[:1])) \
                and not re.search(r"13b", t["caption"], re.I):
            model = True      # 576 visual tokens and no other model named: LLaVA-1.5-7B
        tok = None
        for r in g[heads[0] + 1:]:
            texts = [c for j, c in enumerate(r) if c and names[j] is None] if len(r) == len(names) else [c for c in r if c]
            vals = [(n, number(c)) for n, c in zip(names, r) if n and "%" not in c]
            scored = [(n, v) for n, v in vals if v is not None]
            label = " ".join(dict.fromkeys(texts))
            m = is_llava15(label)
            if m is not None:
                model = m
            if not scored:                      # a section row
                b = budget(" ".join(dict.fromkeys(r)))
                tok = b if b is not None else tok
                continue
            row_tok = budget(r[tokcol]) if tokcol is not None and tokcol < len(r) and r[tokcol] else None
            row_tok = row_tok if row_tok in (*BUDGETS, 576) else None
            first = next((c for c in texts if not re.fullmatch(r"[\d.,%↓()\s-]+", c)), "")
            if FULL.search(first) and not METHODS.search(first) and not re.search(r"\b(192|128|64)\b", label):
                row_tok = 576
            use = row_tok or tok
            if model and use in (*BUDGETS, 576) and len(scored) >= 2 and first:
                out += [{"paper": pid, "table": k, "tokens": use, "method": first, "benchmark": n, "score": v}
                        for n, v in scored]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--show")
    args = ap.parse_args()
    ids = [r["id"] for r in csv.DictReader(open(HERE / "papers.csv")) if r["group"] in ("token", "joint", "low-rank")]
    if args.show:
        ids = [args.show]
    out, per = [], {}
    for pid in ids:
        f = args.cache / f"{pid}.html"
        if f.exists():
            rows = rows_of(pid, f)
            out += rows
            per[pid] = len(rows)
    if args.show:
        seen = {}
        for r in out:
            seen.setdefault((r["table"], r["tokens"], r["method"][:22]), []).append(f"{r['benchmark']}={r['score']}")
        for key, v in seen.items():
            print(key, *v)
        return
    with open(HERE / "tokens_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["paper", "table", "tokens", "method", "benchmark", "score"])
        w.writeheader()
        w.writerows(out)
    print(len(out), "scores;", sum(v > 0 for v in per.values()), "of", len(per), "papers have the setting")
    print({k: v for k, v in per.items()})


if __name__ == "__main__":
    main()
