#!/usr/bin/env python3
"""E1 analysis: names the methods of tokens_raw.csv, then measures (a) how much of each benchmark
the proposed methods retain, (b) how far papers agree on the score of the same baseline in the
same setting, and (c) how the gain each paper claims compares with that disagreement.

    python3 survey/evidence/analyze_tokens.py        # writes tokens.csv and tokens_summary.json
"""
import csv
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = ["GQA", "MMBench", "MME", "POPE", "ScienceQA", "VQAv2", "TextVQA"]
CANON = [("full", r"^(vanilla|llava|upper bound|original|base(line)?|full|dense)(?!.*(fastv|prune|merge|drop|zip|tome|\+))"),
         ("FastV", r"^(vanilla )?fastv(?!.*(window|reverse|\+|v2))"), ("SparseVLM", r"^sparsevlm(?!.*(v1\.5|v2|\+))"),
         ("PDrop", r"^(pdrop|pyramiddrop|pyramid drop)"), ("VisionZip", r"^(visionzip|vz)(?!.*(‡|dyn|\+|-d))"),
         ("DivPrune", r"^divprune(?!.*\+)"), ("DART", r"^dart(?!.*\+)"), ("VisPruner", r"^(vispruner|fastervlm)(?!.*\+)"),
         ("PruMerge+", r"^(llava-?)?prumerge\+"), ("PruMerge", r"^(llava-?)?prumerge(?!\+)"), ("HiRED", r"^hired"),
         ("ToMe", r"^tome"), ("MustDrop", r"^mustdrop"), ("TRIM", r"^(llava-)?trim"), ("FiCoCo-V", r"^ficoco"),
         ("CDPruner", r"^cdpruner"), ("HoloV", r"^holov"), ("Random", r"^random"), ("Pooling", r"^(avg\.? ?)?pool"),
         ("MMTok", r"^mmtok"), ("VScan", r"^vscan"), ("TwigVLM", r"^twigvlm(?!\+)"), ("FlowCut", r"^flowcut"),
         ("SCOPE", r"^scope"), ("VisionTrim", r"^visiontrim"), ("HiPrune", r"^hiprune(?!\+)"), ("ApET", r"^apet"),
         ("V2Drop", r"^v2drop"), ("MoB", r"^mob")]


def clean(m):
    m = re.sub(r"\(ours\)|\bours\b", "", m, flags=re.I)
    m = re.sub(r"[\[(].*$", "", m)                 # citations and venues in brackets
    m = re.sub(r"\s(et al|ECCV|CVPR|ICML|ICLR|NeurIPS|AAAI|EMNLP|ICCV|COLING|arXiv|\d{2}\.\d{2}|\d{4}).*$", "", m)
    return re.sub(r"[†*⋆]", "", m).strip(" -")


def canon(m, tokens):
    c = clean(m).lower()
    for name, pat in CANON:
        if re.search(pat, c):
            return "full" if name == "full" and tokens == 576 else (None if name == "full" else name)
    return None


def main():
    papers = {r["id"]: r for r in csv.DictReader(open(HERE / "papers.csv"))}
    raw = list(csv.DictReader(open(HERE / "tokens_raw.csv")))
    rows = []
    for r in raw:
        own = bool(re.search(r"\bours\b", r["method"], re.I))
        title = papers[r["paper"]]["title"]
        name = canon(r["method"], int(r["tokens"]))
        if own:
            name = canon(title.split(":")[0], 64) or "own"
        if name is None and r["method"].strip() and title.lower().startswith(clean(r["method"]).lower()[:6]):
            name = canon(title.split(":")[0], 64) or "own"     # the paper's method under its own name
            own = True
        if name:
            rows.append({**r, "tokens": int(r["tokens"]), "score": float(r["score"]), "name": name, "own": own})
    # tables that report scores relative to the uncompressed model (1.0 or 100 for it) are left out
    fulls = defaultdict(list)
    for r in rows:
        if r["name"] == "full":
            fulls[r["paper"], r["table"]].append(r["score"])
    relative = {k for k, v in fulls.items() if all(x <= 1.5 for x in v) or all(x == 100.0 for x in v)}
    rows = [r for r in rows if (r["paper"], r["table"]) not in relative and (r["paper"], r["table"]) in fulls]
    # the standard protocol: the uncompressed model scores within these ranges (MME: perception alone,
    # or perception and cognition); other evaluations (subsets, other prompts) are left out
    SANE = {"GQA": (55, 66), "MMBench": (55, 70), "MME": (1300, 2000), "POPE": (80, 90), "ScienceQA": (60, 75),
            "VQAv2": (70, 82), "TextVQA": (40, 62), "SEED": (50, 70), "VizWiz": (40, 60), "MMVet": (20, 40)}
    ok = {(r["paper"], r["table"], r["benchmark"]) for r in rows if r["name"] == "full"
          and SANE.get(r["benchmark"], (0, 1e9))[0] <= r["score"] <= SANE.get(r["benchmark"], (0, 1e9))[1]}
    rows = [r for r in rows if (r["paper"], r["table"], r["benchmark"]) in ok]
    # one value per (paper, name, tokens, benchmark): the first table that reports it
    first = {}
    for r in sorted(rows, key=lambda r: (r["paper"], int(r["table"]))):
        first.setdefault((r["paper"], r["name"], r["tokens"], r["benchmark"]), r)
    rows = list(first.values())
    with open(HERE / "tokens.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["paper", "table", "name", "own", "tokens", "benchmark", "score", "method"])
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in rows)
    full = {(r["paper"], r["benchmark"]): r["score"] for r in rows if r["name"] == "full"}
    out = {"papers": len({r["paper"] for r in rows}), "scores": len(rows)}

    # (0) the uncompressed model itself
    out["full_model"] = {}
    for b in CORE:
        vals = [full[p, bb] for (p, bb) in full if bb == b]
        c = Counter(vals)
        out["full_model"][b] = {"papers": len(vals), "distinct": len(c), "modal": c.most_common(1)[0] if c else None,
                                "range": [min(vals), max(vals)] if vals else None}

    # (a) retention of the proposed methods, per benchmark and budget
    ret = defaultdict(list)
    for r in rows:
        if r["own"] and (r["paper"], r["benchmark"]) in full and r["benchmark"] in CORE and r["tokens"] < 576:
            ret[r["tokens"], r["benchmark"]].append(100 * r["score"] / full[r["paper"], r["benchmark"]])
    out["retention"] = {f"{t}/{b}": {"n": len(v), "median": round(st.median(v), 1),
                                     "q1": round(st.quantiles(v, n=4)[0], 1) if len(v) > 3 else None,
                                     "q3": round(st.quantiles(v, n=4)[2], 1) if len(v) > 3 else None}
                        for (t, b), v in sorted(ret.items())}

    # (b) agreement between papers on the same baseline, budget and benchmark
    rep = defaultdict(dict)
    for r in rows:
        if not r["own"] and r["name"] not in ("full",):
            rep[r["name"], r["tokens"], r["benchmark"]][r["paper"]] = r["score"]
    agree = []
    for (name, t, b), d in rep.items():
        if len(d) >= 5 and b in CORE:
            c = Counter(d.values())
            v, k = c.most_common(1)[0]
            firstp = min(p for p, x in d.items() if x == v)
            agree.append({"method": name, "tokens": t, "benchmark": b, "papers": len(d), "distinct": len(c),
                          "modal": v, "modal_share": round(k / len(d), 2), "modal_first": firstp,
                          "range": round(max(d.values()) - min(d.values()), 1)})
    out["agreement"] = sorted(agree, key=lambda a: (-a["papers"], a["method"], a["tokens"], a["benchmark"]))
    # mean retention of each baseline over the core benchmarks, paper by paper, at each budget
    spread = defaultdict(list)
    for (name, t, b), d in rep.items():
        pass
    per = defaultdict(dict)
    for r in rows:
        if r["benchmark"] in CORE and (r["paper"], r["benchmark"]) in full and r["tokens"] < 576:
            per[r["paper"], r["name"], r["tokens"]][r["benchmark"]] = 100 * r["score"] / full[r["paper"], r["benchmark"]]
    for (p, name, t), d in per.items():
        if len(d) >= 5:
            spread[name, t].append((p, sum(d.values()) / len(d), sorted(d)))
    out["baseline_mean_retention"] = {f"{n}/{t}": {"papers": len(v), "min": round(min(x for _, x, _ in v), 1),
                                                   "max": round(max(x for _, x, _ in v), 1),
                                                   "median": round(st.median(x for _, x, _ in v), 1)}
                                      for (n, t), v in spread.items() if len(v) >= 5}
    # (c) the gain each paper claims: its method against the best baseline of the same table, on the
    # benchmarks both report, at the same budget
    gains = []
    for (p, name, t), d in per.items():
        if not any(r["own"] for r in rows if r["paper"] == p and r["name"] == name):
            continue
        rivals = [(n2, d2) for (p2, n2, t2), d2 in per.items() if p2 == p and t2 == t and n2 != name
                  and n2 not in ("Random", "Pooling")]
        best = None
        for n2, d2 in rivals:
            common = [b for b in d if b in d2]
            if len(common) >= 5:
                g = sum(d[b] - d2[b] for b in common) / len(common)
                if best is None or g < best[1]:
                    best = (n2, g)
        if best:
            gains.append({"paper": p, "method": name, "tokens": t, "best_rival": best[0], "gain": round(best[1], 2)})
    out["claimed_gain"] = sorted(gains, key=lambda g: (g["tokens"], g["paper"]))
    (HERE / "tokens_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("papers", "scores", "full_model")}, indent=0)[:3000])


if __name__ == "__main__":
    main()
