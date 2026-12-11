#!/usr/bin/env python3
"""E4: what the method papers measure, coded from their full texts. Benchmarks and measurements are
read from the tables (headers, first column, captions), where a paper reports what it evaluated;
the code link from the text. Writes audit.csv (one row per paper) and prints the shares per family.

    python3 survey/evidence/audit.py <cache directory>
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from htmltables import read  # noqa: E402

HERE = Path(__file__).resolve().parent
# evaluation studies, benchmarks and surveys: not method papers
NOT_METHODS = set("""2509.21173 2601.15287 2602.13289 2607.08029 2609.06922 2609.29999 2410.20265 2607.24440 2510.07143
    2511.02650 2610.24740 2610.23974 2612.01178 2612.01766 2610.34545 2611.37419 2604.24380 2507.20749 2508.09981 2506.00479
    2503.04982 2502.11501 2411.03312 2604.16462 2609.25376 2611.05093 2603.19131 2610.10552""".split())
GROUPS = {"quantization": "Weights: quantization", "low-rank": "Weights: low rank", "pruning": "Weights: pruning",
          "distillation": "Weights: distillation", "token": "Visual tokens", "kv-cache": "KV cache",
          "joint": "Joint", "action": "Action models"}
FEATURES = {
    "text reading": r"textvqa|docvqa|chartqa|ocrbench|infovqa|ocr-?vqa|\bocr\b|tvqa|vqa-?t\b|vqatext",
    "hallucination beyond POPE": r"chair|hallusion|amber|mmhal|object hal",
    "open-ended generation": r"nocaps|flickr|coco cap|caption|cider|mm-?vet|llava-?bench|llava-?w|llava-?b\b|mmhal",
    "grounding": r"refcoco|grounding|\bgrefcoco|referring",
    "video": r"video-?mme|mvbench|mlvu|egoschema|longvideobench|activitynet|next-?qa|msvd|msrvtt|tgif|perception ?test",
    "safety": r"safety|jailbreak|harmful|refusal|\basr\b|attack success",
    "calibration or consistency": r"\bece\b|calibration error|auroc|consistency|flip|loyalty|agreement with",
    "measured time": r"latency|throughput|tokens?/s|\(ms\)|\bms\b|\(s\)|wall-?clock|time to first|ttft|prefill(ing)? time|fps|runtime|inference time|decoding time|time \(",
    "model released in 2025 or later": r"qwen2\.5|qwen-?2\.5|qwen3|internvl-?3|internvl3|gemma-?3|llava-onevision-1\.5|kimi-vl|smolvlm2|glm-4\.[15]v|minicpm-v-?4|phi-?4|llama-?4|mimo-vl|ovis2",
}
MC = r"mmbench|\bmmb\b|seed|scienceqa|\bsqa\b|mmmu|\bmme\b|ai2d|mmstar|realworldqa|\bgqa\b|vqav2|vqa-?v2|vizwiz|pope|hallusion|blink|mathvista|mmvp|cv-?bench|\bmmb-"


def main():
    cache = Path(sys.argv[1])
    papers = [r for r in csv.DictReader(open(HERE / "papers.csv"))]
    out = []
    for p in papers:
        if p["id"] in NOT_METHODS or p["group"] not in GROUPS:
            continue
        f = cache / f"{p['id']}.html"
        if not f.exists():
            continue
        d = read(f)
        heads = " ".join(" ".join(r) for t in d["tables"] for r in t["grid"][:3]).lower()
        firsts = " ".join(r[0] for t in d["tables"] for r in t["grid"] if r).lower()
        caps = " ".join(t["caption"] for t in d["tables"]).lower() + " " + " ".join(d["captions"]).lower()
        tabletext = heads + " " + firsts + " " + caps
        row = {"id": p["id"], "family": GROUPS[p["group"]], "title": p["title"][:80]}
        for k, pat in FEATURES.items():
            hits = [m for m in re.finditer(pat, tabletext)]
            if k == "measured time":      # inference, not training: no "train" or "gpu-h" just before
                hits = [m for m in hits if not re.search(r"train|gpu-?h|hours", tabletext[max(0, m.start() - 25):m.end() + 8])]
            row[k] = int(bool(hits))
        row["code released"] = int(bool(re.search(r"github\.com|huggingface\.co/|code is available|code will be", d["text"].lower())))
        out.append(row)
    keys = list(FEATURES) + ["code released"]
    with open(HERE / "audit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "family", "title"] + keys)
        w.writeheader()
        w.writerows(out)
    fam = defaultdict(list)
    for r in out:
        fam[r["family"]].append(r)
    fam["All"] = out
    print(f"{'':24s}" + "".join(f"{k[:10]:>11s}" for k in keys))
    for f, rs in fam.items():
        print(f"{f[:20]:20s} {len(rs):3d}" + "".join(f"{100 * sum(r[k] for r in rs) / len(rs):10.0f}%" for k in keys))


if __name__ == "__main__":
    main()
