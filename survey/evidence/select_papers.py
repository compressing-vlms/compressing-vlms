#!/usr/bin/env python3
"""Write survey/evidence/papers.csv: the papers whose full text is read.

Two sources: a hand-picked core list per family (below), which the survey discusses, and every
record of the arXiv search whose title is about reducing visual tokens of images and whose arXiv
comment names a peer-reviewed venue, for the synthesis of published results.
"""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = {
    "quantization": """2410.08119 2412.19509 2502.00425 2508.03351 2509.18763 2509.21173 2509.23729 2510.04547
        2511.08914 2601.15287 2602.01037 2602.07899 2602.13289 2602.24059 2603.04800 2603.17809 2605.19929
        2606.17118 2607.01876 2607.08029 2607.21076 2608.26581 2609.06922 2609.25492 2609.29999 2609.34765
        2609.34884 2611.32096 2410.20265 2408.03735 2607.24440 2609.19683 2609.16689""",
    "low-rank": """2510.16292 2604.02570 2606.00573 2602.00135 2502.01403 2510.05544 2503.05936 2611.15569
        2310.10700 2610.10552""",
    "pruning": """2310.02998 2404.05621 2404.02424 2403.07839 2301.13741 2503.15369 2504.09897 2506.12826
        2507.20749 2507.23362 2511.19518 2511.19676 2602.00247 2603.06270 2603.16001 2604.02956 2604.24380
        2604.16502 2605.25842 2608.06901 2610.01434 2612.15336 2611.05927 2505.16104 2510.08464""",
    "token": """2403.06764 2403.15388 2410.04417 2410.17247 2412.04467 2503.02175 2412.13180 2408.10945 2502.11501
        2506.10967 2510.24214 2505.22654 2504.08966 2503.18278 2405.19315 2405.17430 2406.12275 2501.03895
        2407.02392 2411.03312 2501.05179 2504.00502 2505.10118 2505.18757 2601.22674 2602.03060 2602.02951
        2510.07143 2511.02650 2610.24740 2610.23974 2604.16462 2612.01178 2612.01766 2411.17686 2412.06263
        2508.18264 2512.08240 2610.34545 2609.35232 2411.15024 2410.17434 2503.11187 2501.01986 2510.18269
        2602.08024 2605.30010 2512.10324 2606.24286""",
    "kv-cache": """2410.23317 2406.18139 2407.18121 2412.03409 2503.16257 2502.14882 2506.15745 2510.20707 2606.03075
        2511.16786 2609.35800 2611.07593 2606.14782 2611.37419 2605.16439 2509.00419""",
    "distillation": """2410.16236 2408.15881 2407.19409 2412.01282 2511.21106 2512.22238 2603.21426 2607.02593
        2504.05299 2412.13303""",
    "joint": """2604.17320 2604.02816 2609.34867 2508.09981 2506.00479 2503.04982 2412.00876 2505.19235""",
    "reliability": """2503.06794 2603.25035 2603.26769 2609.35002 2601.21531 2601.12042 2610.09703 2607.22716
        2506.00534 2604.12035""",
    "deployment": """2610.20136 2607.09520 2610.40039 2611.00036 2607.23373""",
    "action": """2602.03782 2506.07530 2602.20309 2609.25376 2611.05093 2509.09090 2603.19131""",
}
VENUE = re.compile(r"CVPR|ICCV|ECCV|ICLR|ICML|NeurIPS|AAAI|\bACL\b|EMNLP|NAACL|TMLR|IJCAI|ACM MM|ACM Multimedia|"
                   r"WACV|COLING|EACL|IJCV|Findings of|Transactions on Machine", re.I)
TOKEN = re.compile(r"token|visual redundan|vision.{0,20}(prun|compress)|acceler", re.I)
ACT = re.compile(r"prun|merg|compress|reduc|drop|efficien|accelerat|faster|redundan|spars|skip|condens|trim|fewer|"
                 r"select|less is|discard|coverage|free lunch", re.I)
OTHER = re.compile(r"video|stream|3d|spatio|temporal|\bVLA\b|action|driving|navigation|robot|document|OCR|medical|"
                   r"patholog|audio|omni|embedding|rerank|diffusion|chem|table|speculative|grounding|segmentation|"
                   r"referring|detect|unified multimodal models|scene|workshop|negation|continual|jailbreak|"
                   r"hallucination|attack|leak|adversarial|training efficiency|diffusion", re.I)


def main():
    rows = {r["id"]: r for r in csv.DictReader(open(HERE.parent / "search" / "records.csv"))}
    out, seen = [], set()
    for fam, ids in CORE.items():
        for i in ids.split():
            if i not in seen:
                seen.add(i)
                out.append({"id": i, "group": fam, "why": "core", "title": rows.get(i, {}).get("title", "")})
    for i, r in rows.items():
        venue = VENUE.search(r["comment"] + " " + r["journal_ref"])
        if (i not in seen and venue and TOKEN.search(r["title"]) and ACT.search(r["title"])
                and not OTHER.search(r["title"]) and "orkshop" not in r["comment"]
                and r["published"] >= "2024"):
            seen.add(i)
            out.append({"id": i, "group": "token", "why": "published, image tokens", "title": r["title"]})
    with open(HERE / "papers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "group", "why", "title"])
        w.writeheader()
        w.writerows(out)
    n = sum(r["why"] == "core" for r in out)
    print(f"{len(out)} papers: {n} core, {len(out) - n} more on image tokens")


if __name__ == "__main__":
    main()
