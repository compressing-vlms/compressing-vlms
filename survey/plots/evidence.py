#!/usr/bin/env python3
"""Figures of the evidence synthesis: what published results show (four panels), and what the
method papers measure (one panel). Reads survey/evidence/{tokens.csv, quant.csv, audit.csv}.

    .venv/bin/python survey/plots/evidence.py
"""
import csv
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import BLACK, BLUE, GOLD, ORANGE, PURPLE, SKY, WIDTH, save  # noqa: E402

EV = Path(__file__).resolve().parents[1] / "evidence"
CORE = ["GQA", "MMBench", "MME", "POPE", "ScienceQA", "VQAv2", "TextVQA"]
rng = np.random.default_rng(0)


def jitter(n, w=0.14):
    return rng.uniform(-w, w, n)


def evidence():
    rows = list(csv.DictReader(open(EV / "tokens.csv")))
    for r in rows:
        r["score"] = float(r["score"])
        r["tokens"] = int(r["tokens"])
        r["own"] = r["own"] == "True"
    full = {(r["paper"], r["benchmark"]): r["score"] for r in rows if r["name"] == "full"}
    s = json.loads((EV / "tokens_summary.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), gridspec_kw={"hspace": 0.66, "wspace": 0.5})
    (a, b), (c, d) = axes

    # (a) the uncompressed model, as each paper reports it, relative to the most frequent value
    order = ["GQA", "VQAv2", "TextVQA", "ScienceQA", "POPE", "MMBench"]      # MME: two scales in use
    for k, bm in enumerate(order):
        vals = [v for (p, bb), v in full.items() if bb == bm]
        mode = Counter(vals).most_common(1)[0][0]
        y = [100 * v / mode for v in vals]
        a.plot(k + jitter(len(y)), y, "o", color=BLUE, markersize=3.2, alpha=0.85, markeredgewidth=0)
    a.set_xticks(range(len(order)), order, rotation=35, ha="right")
    a.set_ylabel("Score of the uncompressed\nmodel (% of the usual value)")
    a.set_ylim(78, 104)
    a.set_title("(a)", loc="left", fontsize=9, fontweight="bold", x=-0.3)

    # (b) what the proposed methods keep of each benchmark at 64 of 576 tokens
    ret = defaultdict(list)
    for r in rows:
        if r["own"] and r["tokens"] == 64 and r["benchmark"] in CORE and (r["paper"], r["benchmark"]) in full:
            ret[r["benchmark"]].append(100 * r["score"] / full[r["paper"], r["benchmark"]])
    order_b = sorted(CORE, key=lambda x: st.median(ret[x]))
    for k, bm in enumerate(order_b):
        v = ret[bm]
        b.plot(k + jitter(len(v)), v, "o", color=ORANGE, markersize=3.2, alpha=0.85, markeredgewidth=0)
        b.plot([k - 0.3, k + 0.3], [st.median(v)] * 2, color=BLACK, linewidth=1.8)
    b.axhline(100, color=BLACK, linewidth=0.6, linestyle=":")
    b.set_xticks(range(len(order_b)), order_b, rotation=35, ha="right")
    b.set_ylabel("Score kept with 64 of 576\nvisual tokens (%)")
    b.set_ylim(84, 104)
    b.set_title("(b)", loc="left", fontsize=9, fontweight="bold", x=-0.3)

    # (c) the same baseline across papers, against the gain papers claim over their best baseline
    per = defaultdict(dict)
    for r in rows:
        if r["benchmark"] in CORE and r["tokens"] == 64 and (r["paper"], r["benchmark"]) in full and not r["own"]:
            per[r["paper"], r["name"]][r["benchmark"]] = 100 * r["score"] / full[r["paper"], r["benchmark"]]
    names = ["FastV", "PDrop", "SparseVLM", "DART", "VisPruner", "VisionZip", "DivPrune"]
    for k, n in enumerate(names):
        v = [sum(dd.values()) / len(dd) for (p, nn), dd in per.items() if nn == n and len(dd) >= 5]
        c.plot(v, k + jitter(len(v), 0.18), "o", color=PURPLE, markersize=3.2, alpha=0.8, markeredgewidth=0)
        names[k] = f"{n} ({len(v)})"
    gains = [g["gain"] for g in s["claimed_gain"] if g["tokens"] == 64]
    gm, q1, q3 = st.median(gains), *st.quantiles(gains, n=4)[::2]
    y0 = len(names) + 0.1
    c.plot([68, 68 + gm], [y0, y0], color=BLACK, linewidth=2.4, solid_capstyle="butt")
    c.text(68 + gm + 0.8, y0, f"median gain that papers claim over their\nbest baseline: {gm:.1f} points ({len(gains)} papers)",
           va="center", fontsize=7)
    c.set_yticks(range(len(names)), names)
    c.set_ylim(-0.7, len(names) + 0.9)
    c.set_xlim(68, 100)
    c.set_xlabel("Score kept with 64 tokens, mean\nof the benchmarks (%)")
    c.set_title("(c)", loc="left", fontsize=9, fontweight="bold", x=-0.3)

    # (d) the gain of MBQ over plain rounding, in its own paper and in later ones
    q = list(csv.DictReader(open(EV / "quant.csv")))
    mods = ["LLaVA-OneVision-7B", "InternVL2-8B", "Qwen2-VL-7B"]
    src = {"2412.19509": ("MBQ's own paper", BLACK, "o"), "2603.17809": ("QIG's paper", ORANGE, "s"),
           "2609.34765": ("Balanced Fitting's paper", BLUE, "^")}
    xt, xs = [], []
    for k, (m, bits) in enumerate([(m, b) for b in ("W4A8", "W3A16") for m in mods]):
        x = k + (0.6 if bits == "W3A16" else 0)
        xs.append(x)
        xt.append({"LLaVA-OneVision-7B": "LLaVA-OV-7B", "InternVL2-8B": "InternVL2-8B", "Qwen2-VL-7B": "Qwen2-VL-7B"}[m])
        for j, (pid, (lab, col, mk)) in enumerate(src.items()):
            dd = {(r["method"], r["benchmark"]): float(r["score"]) for r in q
                  if r["paper"] == pid and r["model"] == m and r["bits"] == bits}
            common = [bm for (mm, bm) in dd if mm == "RTN" and ("MBQ", bm) in dd]
            if common:
                g = sum(dd["MBQ", bm] - dd["RTN", bm] for bm in common) / len(common)
                d.plot(x + (j - 1) * 0.22, g, mk, color=col, markersize=4.6, label=lab if k == 0 else None,
                       clip_on=False)
    d.text(1, 19.0, "W4A8", ha="center", fontsize=8)
    d.text(4.6, 19.0, "W3A16", ha="center", fontsize=8)
    d.axhline(0, color=BLACK, linewidth=0.6, linestyle=":")
    d.set_xticks(xs, xt, rotation=35, ha="right")
    d.set_ylabel("Gain of MBQ over\nrounding (points)")
    d.set_ylim(-1, 20)
    d.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(0.0, 0.86))
    d.set_title("(d)", loc="left", fontsize=9, fontweight="bold", x=-0.3)
    save(fig, "evidence")


def audit():
    rows = list(csv.DictReader(open(EV / "audit.csv")))
    feats = [("model released in 2025 or later", "A model released in 2025 or later"),
             ("measured time", "Time measured on hardware"), ("text reading", "Reading text in images"),
             ("open-ended generation", "Open-ended generation"), ("video", "Video"), ("grounding", "Grounding"),
             ("calibration or consistency", "Confidence or answer stability"),
             ("hallucination beyond POPE", "Hallucination beyond POPE"), ("safety", "Safety")]
    fams = [("Visual tokens", ORANGE, "o"), ("Weights: quantization", BLUE, "s"), ("Weights: pruning", SKY, "D"),
            ("Weights: low rank", PURPLE, "^"), ("KV cache", GOLD, "v")]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    for k, (f, lab) in enumerate(feats):
        y = len(feats) - 1 - k
        allv = 100 * sum(int(r[f]) for r in rows) / len(rows)
        ax.plot([0, allv], [y, y], color=BLACK, linewidth=0.6, linestyle=":")
        for j, (fam, col, mk) in enumerate(fams):
            rs = [r for r in rows if r["family"] == fam]
            v = 100 * sum(int(r[f]) for r in rs) / len(rs)
            ax.plot(v, y + (j - 2) * 0.09, mk, color=col, markersize=4.6, clip_on=False,
                    label=f"{(lambda x: x[0].upper() + x[1:])(fam.replace('Weights: ', ''))} ({len(rs)})" if k == 0 else None)
        ax.plot(allv, y, "|", color=BLACK, markersize=11, markeredgewidth=2,
                label=f"All method papers ({len(rows)})" if k == 0 else None)
    ax.set_yticks(range(len(feats)), [lab for _, lab in feats][::-1])
    ax.set_xlim(-1.5, 100)
    ax.set_xlabel("Method papers that evaluate it (%)")
    ax.legend(loc="lower right", fontsize=7, ncols=2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    save(fig, "audit")


if __name__ == "__main__":
    evidence()
    audit()
