#!/usr/bin/env python3
"""How many papers of the arXiv search fall in each cell of the survey's grid (what is compressed,
and how). The small cells were assigned by hand from the titles and abstracts of records.csv; the
visual-token cell is counted by title pattern, and its precision was judged on a random sample of
80 titles (random.seed(0)): 67 of the 80 are about reducing visual tokens.

    python3 survey/search/effort.py        # writes effort.csv and prints the counts
"""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = {
    "weights, quantization": """2408.03735 2408.13402 2409.17634 2410.08119 2410.20265 2412.01034 2412.19509 2502.00425
        2505.15304 2505.21567 2506.07530 2508.03351 2509.09090 2509.18763 2509.21173 2509.23729 2510.04547 2510.10560
        2510.21879 2511.08914 2511.15411 2601.02888 2601.15287 2602.01037 2602.03782 2602.07849 2602.07899 2602.13289
        2602.13710 2602.20309 2602.24059 2603.03380 2603.04800 2603.07904 2603.17809 2603.26770 2604.02816 2604.11572
        2604.17320 2605.19929 2605.24011 2605.26415 2605.28803 2606.17118 2607.01876 2607.08029 2607.20981 2607.21076
        2607.24148 2607.24440 2608.21134 2608.26581 2609.06922 2609.16689 2609.19683 2609.24433 2609.24875 2609.25376
        2609.25492 2609.29999 2609.34765 2609.34867 2609.34884 2609.35570 2609.36828 2610.02666 2610.15675 2610.33074
        2610.38661 2610.41408 2611.03557 2611.05093 2611.08216 2611.25670 2611.30178 2611.32096 2611.41603 2612.02106
        2612.16186""",
    "weights, low rank": """2310.10700 2502.01403 2503.05936 2510.05544 2510.16292 2602.00135 2604.02570 2606.00573""",
    "weights, pruning": """2310.02998 2312.05795 2403.07839 2404.02424 2404.05621 2503.15369 2504.09897 2505.16104
        2506.12826 2507.20749 2507.23362 2509.25584 2509.26235 2510.08464 2511.15690 2511.18692 2511.19518 2511.19676
        2512.02351 2602.22896 2503.20384 2603.06270 2603.14219 2603.16001 2603.20275 2604.02956 2604.16502 2604.24380
        2605.25842 2607.16316 2607.17052 2608.06901 2609.19579 2610.01434 2610.23880 2610.26487 2611.05927 2611.31240
        2611.36226 2612.12571 2612.15336""",
    "cache, quantization": "2501.15021 2502.14882 2503.16257 2605.02262 2609.35800 2612.04275",
    "cache, low rank": "2601.11464 2611.15569 2610.10552",
    "cache, eviction": """2406.18139 2407.18121 2410.23317 2412.03409 2412.04652 2502.17599 2503.00540 2503.08461 2503.23956
        2505.15269 2506.15724 2506.15745 2506.19225 2506.21184 2507.20613 2508.15717 2509.00419 2509.21354 2510.00536
        2510.19183 2510.20707 2510.25600 2511.05534 2511.07278 2511.11106 2511.16786 2512.12284 2601.14724 2602.01901
        2602.02197 2602.14236 2602.18434 2603.00188 2604.05887 2605.04075 2605.00789 2605.16439 2605.17447 2606.01790
        2606.03075 2607.22586 2606.14782 2609.13012 2608.24063 2609.06663 2610.29229 2611.07593 2611.36649 2611.37419
        2611.41446 2612.07418""",
}
TOKEN = re.compile(r"token", re.I)
ACT = re.compile(r"prun|merg|compress|reduc|drop|efficien|accelerat|fast|redundan|spars|skip|condens|squeez|budget|"
                 r"lightweight|free lunch|less is|fewer|trim|discard|economi|zip|select|matryoshka|adaptive|dynamic", re.I)


def main():
    rows = {r["id"]: r for r in csv.DictReader(open(HERE / "records.csv"))}
    out = [{"id": i, "cell": c, "title": rows.get(i, {}).get("title", "")} for c, ids in CELLS.items() for i in ids.split()]
    tok = [r for r in rows.values() if "token" in r["families"].split("|") and TOKEN.search(r["title"])
           and ACT.search(r["title"])]
    out += [{"id": r["id"], "cell": "visual tokens (title pattern)", "title": r["title"]} for r in tok]
    with open(HERE / "effort.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "cell", "title"])
        w.writeheader()
        w.writerows(out)
    for c in list(CELLS) + ["visual tokens (title pattern)"]:
        print(f"{c:32s} {sum(o['cell'] == c for o in out):4d}")
    print("visual tokens, corrected for precision:", round(len(tok) * 67 / 80, -1))
    missing = [o["id"] for o in out if not o["title"]]
    print("not in records.csv (found by other searches):", missing)


if __name__ == "__main__":
    main()
