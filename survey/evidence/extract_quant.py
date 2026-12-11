#!/usr/bin/env python3
"""E2: post-training quantization of VLMs in the protocol that MBQ set (weights at 3 or 4 bits, the
same three models), as each paper's own tables report it. Writes quant.csv, one row per reported score.

    python3 survey/evidence/extract_quant.py <cache directory>
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from htmltables import number, read  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL = [("LLaVA-OneVision-7B", r"(llava[- ]?(one ?vision|ov)).{0,6}7b"), ("InternVL2-8B", r"internvl2-?8b"),
         ("Qwen2-VL-7B", r"qwen2-?vl-?7b")]
METHOD = [("RTN", r"^rtn"), ("GPTQ", r"^gptq"), ("AWQ", r"^awq"), ("SmoothQuant", r"^(sq|smoothquant)"), ("MBQ", r"^mbq(?!.*rot)"),
          ("Q-VLM", r"^q-?vlm"), ("QIG", r"^qig"), ("MQuant", r"^mquant"), ("own", r"ours|^tlq|^rgsq|^c-?ptq|^rrq|^splitq|^subrot")]
BENCH = [("MMMU", r"^mmmu"), ("SEED", r"^seed(-?bench)?$"), ("SEED2+", r"^seed(bench)?-?2"), ("OCRBench", r"^ocr"), ("VizWiz", r"^(vizwiz|vw)"),
         ("ScienceQA", r"^(scienceqa|sqa|sciqa)"), ("TextVQA", r"^(textvqa|tqa|textval)"), ("ChartQA", r"^(chartqa|cqa|chart$)"),
         ("AI2D", r"^ai2d"), ("DocVQA", r"^doc")]
BITS = [("FP16", r"^(fp16|fp|bf16|full prec)"), ("W3A16", r"^w3(a16)?$"), ("W4A8", r"^w4a8$"), ("W4A6", r"^w4a6$"), ("W4A4", r"^w4a4$")]


def match(table, cell):
    c = re.sub(r"[\s*†‡]", "", cell).lower()
    for name, pat in table:
        if re.search(pat.replace(" ?", "").replace("[- ]?", "-?"), c):
            return name
    return None


def rows_of(pid, path):
    out = []
    for k, t in enumerate(read(path)["tables"]):
        bench = None
        model = bits = None
        for r in t["grid"]:
            names = [match(BENCH, c) for c in r]
            if sum(n is not None for n in names) >= 3:
                bench = names
                continue
            if bench is None:
                continue
            for c in r[:3]:
                m, b = match(MODEL, c), match(BITS, c)
                if m:
                    model = m
                elif re.search(r"vl-?2b|vl2-?26b|72b|ov.{0,3}0\.5b|minicpm|7b|8b|32b", c, re.I) and len(c) < 40:
                    model = None
                bits = b or bits
            method = next((match(METHOD, c) for c in r[:4] if match(METHOD, c)), None)
            if match(BITS, r[0]) == "FP16" or any(match(BITS, c) == "FP16" for c in r[:3]):
                method, use = "FP16", "FP16"
            else:
                use = bits
            if model and use and method:
                for n, c in zip(bench, r):
                    v = number(c)
                    if n and v is not None:
                        out.append({"paper": pid, "table": k, "model": model, "bits": use, "method": method,
                                    "benchmark": n, "score": v})
    return out


def main():
    cache = Path(sys.argv[1])
    papers = [r["id"] for r in csv.DictReader(open(HERE / "papers.csv")) if r["group"] in ("quantization", "joint")]
    out = []
    for pid in papers:
        f = cache / f"{pid}.html"
        if f.exists():
            out += rows_of(pid, f)
    seen, uniq = set(), []
    for r in out:
        key = tuple(r[k] for k in ("paper", "model", "bits", "method", "benchmark"))
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    with open(HERE / "quant.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(uniq[0]))
        w.writeheader()
        w.writerows(uniq)
    print(len(uniq), "scores from", len({r['paper'] for r in uniq}), "papers")
    # gain over RTN, averaged over the benchmarks a paper reports for both
    for model in [m for m, _ in MODEL]:
        for bits in ("W3A16", "W4A8"):
            for pid in sorted({r["paper"] for r in uniq}):
                d = {(r["method"], r["benchmark"]): r["score"] for r in uniq
                     if r["paper"] == pid and r["model"] == model and r["bits"] == bits}
                rtn = {b: s for (m, b), s in d.items() if m == "RTN"}
                if not rtn:
                    continue
                line = []
                for m in ("AWQ", "SmoothQuant", "MBQ", "Q-VLM", "QIG", "own"):
                    common = [b for b in rtn if (m, b) in d]
                    if common:
                        line.append(f"{m} {sum(d[m, b] - rtn[b] for b in common) / len(common):+.1f} ({len(common)})")
                print(f"{model:20s} {bits:6s} {pid}: RTN over {len(rtn)} benchmarks; gains: {'; '.join(line)}")


if __name__ == "__main__":
    main()
