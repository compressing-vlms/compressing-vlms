#!/usr/bin/env python3
"""Read the tensor shapes of public checkpoints from their safetensors headers (HTTP range
requests, no weights downloaded) and count the parameters of each component.

    python3 survey/cost/fetch_shapes.py        # writes survey/cost/shapes.json
"""
import json
import re
import struct
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOS = ["llava-hf/llava-1.5-7b-hf", "Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct",
         "OpenGVLab/InternVL3-8B-hf",
         "Qwen/Qwen3-VL-8B-Instruct", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"]


def get(url, rng=None):
    req = urllib.request.Request(url, headers={"User-Agent": "shape-reader/0.1",
                                               **({"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def header(url):
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    return json.loads(get(url, (8, 8 + n - 1)))


def component(name):
    if re.search(r"lm_head|embed_tokens|wte", name):
        return "embedding and head"
    if re.search(r"visual|vision|multi_modal_projector|connector|mlp1|merger", name):
        if re.search(r"merger|projector|connector|mlp1", name):
            return "connector"
        return "vision encoder"
    return "language model"


def main():
    out = {}
    for repo in REPOS:
        base = f"https://huggingface.co/{repo}/resolve/main/"
        idx = json.loads(get(base + "model.safetensors.index.json"))
        files = sorted(set(idx["weight_map"].values()))
        shapes = {}
        for f in files:
            for k, v in header(base + f).items():
                if k != "__metadata__":
                    shapes[k] = (v["shape"], v["dtype"])
        tot = defaultdict(int)
        for k, (shape, _) in shapes.items():
            n = 1
            for d in shape:
                n *= d
            tot[component(k)] += n
        out[repo] = {"params": dict(tot), "dtypes": sorted({d for _, d in shapes.values()})}
        print(repo, {k: f"{v/1e6:.1f}M" for k, v in tot.items()}, f"total {sum(tot.values())/1e9:.3f}B",
              out[repo]["dtypes"])
    (HERE / "shapes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
