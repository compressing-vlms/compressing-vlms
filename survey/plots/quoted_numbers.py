#!/usr/bin/env python3
"""Every number that the paper quotes from this project's own analyses, as LaTeX macros, so that
none is typed by hand. Writes paper/tables/numbers.tex.

    python3 survey/plots/quoted_numbers.py
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "survey" / "cost"))
from cost_model import MODELS, TEXT, bound, cost, head_rank_share  # noqa: E402

EV = ROOT / "survey" / "evidence"
sys.path.insert(0, str(ROOT / "survey" / "plots"))
from paths import TABLES  # noqa: E402

OUT = TABLES / "numbers.tex"


def fmt(x, nd=1):
    return f"{x:,.{nd}f}".replace(",", "{,}")


def main():
    m = {}
    # literature search and reading list
    counts = list(csv.DictReader(open(ROOT / "survey" / "search" / "counts.csv")))
    records = list(csv.DictReader(open(ROOT / "survey" / "search" / "records.csv")))
    m["searchTotal"] = f"{len(records):,}".replace(",", "{,}")
    m["searchQueries"] = str(len(counts))
    papers = list(csv.DictReader(open(EV / "papers.csv")))
    fetched = [p for p in papers if p["id"] != "2604.16502"]          # withdrawn by its authors
    m["nread"] = str(len(fetched))
    m["ncore"] = str(sum(p["why"] == "core" for p in fetched))
    m["nmore"] = str(sum(p["why"] != "core" for p in fetched))
    effort = list(csv.DictReader(open(ROOT / "survey" / "search" / "effort.csv")))
    cell = lambda c: sum(e["cell"] == c for e in effort)  # noqa: E731
    m["effortWeights"] = str(cell("weights, quantization") + cell("weights, low rank") + cell("weights, pruning") + 1)
    m["effortLowRank"] = str(cell("weights, low rank") + 1)          # and JW-SVD, in ACL 2026 only
    m["effortCache"] = str(cell("cache, quantization") + cell("cache, low rank") + cell("cache, eviction"))
    m["effortTokens"] = str(int(round(cell("visual tokens (title pattern)") * 67 / 80, -1)))

    # cost model
    for key, name in (("LLaVA", "LLaVA-1.5-7B"), ("Qwen", "Qwen2.5-VL-7B"), ("QwenThree", "Qwen3-VL-8B")):
        s, e = bound(name, 1 / 9)
        lm = MODELS[name]["lm"]
        part = lm.parts()
        tot = sum(part.values())
        qkv = (part["Q"] + part["K"] + part["V"]) / tot
        m[f"costEnc{key}"] = fmt(100 * e, 0)
        m[f"costSpeed{key}"] = fmt(s, 1)
        m[f"costKV{key}"] = fmt(lm.kv * 2 / 1024, 0)
        m[f"costQKV{key}"] = fmt(100 * qkv, 0)
        m[f"costQKVhalf{key}"] = fmt(50 * qkv, 1)
        m[f"costFFN{key}"] = fmt(100 * part["FFN"] / tot, 0)
        m[f"costTokens{key}"] = f"{MODELS[name]['image']:,}".replace(",", "{,}")
    c = cost("Qwen2.5-VL-7B", "image")
    m["costKVshareQwen"] = fmt(100 * c["kv"] / c["decode"], 1)
    m["costMemQwen"] = fmt(c["memory"], 0)
    m["costKVratio"] = fmt(MODELS["LLaVA-1.5-7B"]["lm"].kv / MODELS["Qwen2.5-VL-7B"]["lm"].kv, 0)

    # E1: token reduction
    d = json.loads((EV / "tokens_summary.json").read_text())
    m["EtokPapers"] = str(d["papers"])
    m["EtokScores"] = f"{d['scores']:,}".replace(",", "{,}")
    for b, k in (("MMBench", "MMB"), ("POPE", "POPE")):
        v = d["full_model"][b]
        m[f"Efull{k}distinct"] = str(v["distinct"])
        m[f"Efull{k}papers"] = str(v["papers"])
        m[f"Efull{k}low"] = fmt(v["range"][0], 1)
        m[f"Efull{k}high"] = fmt(v["range"][1], 1)
    for b, k in (("POPE", "POPE"), ("ScienceQA", "SQA"), ("GQA", "GQA"), ("MME", "MME")):
        m[f"Eret{k}"] = fmt(d["retention"][f"64/{b}"]["median"], 0)
    for n, k in (("FastV", "FastV"), ("PDrop", "PDrop")):
        v = d["baseline_mean_retention"][f"{n}/64"]
        m[f"Ebase{k}min"], m[f"Ebase{k}max"], m[f"Ebase{k}papers"] = fmt(v["min"], 0), fmt(v["max"], 0), str(v["papers"])
    g = [x["gain"] for x in d["claimed_gain"] if x["tokens"] == 64]
    q1, med, q3 = st.quantiles(g, n=4)
    m["EgainMed"], m["EgainLow"], m["EgainHigh"], m["EgainPapers"] = fmt(med, 1), fmt(q1, 1), fmt(q3, 1), str(len(g))
    ag = {(a["method"], a["benchmark"]): a for a in d["agreement"] if a["tokens"] == 64}
    m["EagreeFastVshare"] = fmt(100 * ag["FastV", "GQA"]["modal_share"], 0)
    m["EagreeFastVpapers"] = str(ag["FastV", "GQA"]["papers"])
    m["EagreeVZshare"] = fmt(100 * ag["VisionZip", "ScienceQA"]["modal_share"], 0)

    # E2: quantization
    q = list(csv.DictReader(open(EV / "quant.csv")))
    m["EquantPapers"] = str(len({r["paper"] for r in q}))

    def gain(pid, model, bits):
        dd = {(r["method"], r["benchmark"]): float(r["score"]) for r in q
              if r["paper"] == pid and r["model"] == model and r["bits"] == bits}
        common = [b for (mm, b) in dd if mm == "RTN" and ("MBQ", b) in dd]
        return sum(dd["MBQ", b] - dd["RTN", b] for b in common) / len(common)
    for pid, k in (("2412.19509", "Own"), ("2603.17809", "QIG"), ("2609.34765", "BF")):
        m[f"Embq{k}"] = fmt(gain(pid, "LLaVA-OneVision-7B", "W4A8"), 1)
        m[f"Embq{k}Three"] = fmt(gain(pid, "LLaVA-OneVision-7B", "W3A16"), 1)
    sqa = {r["paper"]: float(r["score"]) for r in q if r["model"] == "LLaVA-OneVision-7B" and r["method"] == "FP16"
           and r["benchmark"] == "ScienceQA" and r["bits"] == "FP16"}
    m["EsqaMBQ"] = fmt(sqa["2412.19509"], 1)
    later = [v for p, v in sqa.items() if p in ("2603.17809", "2607.21076", "2609.34765")]   # their own runs
    m["EsqaLater"] = f"{fmt(min(later), 1)} to {fmt(max(later), 1)}" if min(later) != max(later) else fmt(min(later), 1)

    # QIG against MBQ, paper by paper and setting by setting
    def margin(pid):
        out = []
        for model in ("LLaVA-OneVision-7B", "InternVL2-8B", "Qwen2-VL-7B"):
            for bits in ("W3A16", "W4A8"):
                dd = {(r["method"], r["benchmark"]): float(r["score"]) for r in q
                      if r["paper"] == pid and r["model"] == model and r["bits"] == bits}
                common = [b for (mm, b) in dd if mm == "MBQ" and ("QIG", b) in dd]
                if common:
                    out.append(sum(dd["QIG", b] - dd["MBQ", b] for b in common) / len(common))
        return out
    own, later = margin("2603.17809"), margin("2607.21076") + margin("2609.34765")
    m["EqigOwnMin"], m["EqigOwnMax"] = fmt(min(own), 1), fmt(max(own), 1)
    m["EqigLaterMin"], m["EqigLaterMax"] = fmt(min(later), 1), fmt(max(later), 1)

    # E4: audit
    a = list(csv.DictReader(open(EV / "audit.csv")))
    share = lambda k: fmt(100 * sum(int(r[k]) for r in a) / len(a), 0)  # noqa: E731
    m["auditPapers"] = str(len(a))
    for k, f in (("Safety", "safety"), ("Hall", "hallucination beyond POPE"), ("Conf", "calibration or consistency"),
                 ("New", "model released in 2025 or later"), ("OCR", "text reading"), ("Time", "measured time"),
                 ("Ground", "grounding")):
        m[f"audit{k}"] = share(f)

    OUT.write_text("% generated by survey/plots/quoted_numbers.py\n" +
                   "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    for k, v in m.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
