#!/usr/bin/env python3
"""Analytical cost of a VLM request: memory, prefill MACs, and bytes read per decoding step.

Dimensions come from public configuration files; shapes.json (fetch_shapes.py) holds the parameter
counts of each component, read from the checkpoints, and the model below is checked against them.
Biases, norms and positional terms are ignored. A MAC count says nothing about wall time on a
given machine: ratios of MACs bound what an ideal implementation can gain.

    python3 survey/cost/cost_model.py              # prints the checks and the numbers quoted
"""
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT, OUT = 64, 128          # prompt text and generated tokens of every workload


@dataclass
class LM:
    d: int; L: int; h: int; k: int; dh: int; ff: int; V: int
    tied: bool = False

    def parts(self):                 # parameters per layer of each group of matrices
        return {"Q": self.d * self.h * self.dh, "K": self.d * self.k * self.dh,
                "V": self.d * self.k * self.dh, "O": self.d * self.h * self.dh, "FFN": 3 * self.d * self.ff}

    @property
    def params(self):                # attention and FFN matrices
        return self.L * sum(self.parts().values())

    @property
    def head(self):
        return self.d * self.V

    @property
    def kv(self):                    # values cached per token
        return 2 * self.L * self.k * self.dh

    def prefill(self, n, scale=1.0):  # MACs for n tokens, causal attention; scale: share of the matrices kept
        return n * self.params * scale + self.L * 2 * self.h * self.dh * n * n / 2


@dataclass
class ViT:
    d: int; L: int; ff: int; ff_mats: int; per_token: int; extra: int = 0
    full_blocks: int = None; window: int = None

    @property
    def params(self):
        return self.L * (4 * self.d * self.d + self.ff_mats * self.d * self.ff)

    def macs(self, tokens_per_view, views=1):
        """Encoding `views` views (tiles, or temporal patches of a video) of that many tokens."""
        n = tokens_per_view * self.per_token + self.extra
        full = self.L if self.full_blocks is None else self.full_blocks
        att = 2 * self.d * n * n * full
        if self.window:
            att += 2 * self.d * n * self.window * (self.L - full)
        return views * (n * self.params + att)


QWEN_VIT = dict(d=1280, L=32, ff=3420, ff_mats=3, per_token=4, full_blocks=4, window=64)
# image: visual tokens of one 1024 x 1024 image, after each model's own resizing
MODELS = {
    "LLaVA-1.5-7B": dict(repo="llava-hf/llava-1.5-7b-hf", lm=LM(4096, 32, 32, 32, 128, 11008, 32064),
                         # CLIP ViT-L/14 at 336 px; the model reads the output of block 23 of 24
                         vit=ViT(1024, 23, 4096, 2, 1, extra=1), image=576),
    "Qwen2.5-VL-7B": dict(repo="Qwen/Qwen2.5-VL-7B-Instruct", lm=LM(3584, 28, 28, 4, 128, 18944, 152064),
                          vit=ViT(**QWEN_VIT), image=37 * 37),
    "Qwen3-VL-8B": dict(repo="Qwen/Qwen3-VL-8B-Instruct", lm=LM(4096, 36, 32, 8, 128, 12288, 151936),
                        vit=ViT(1152, 27, 4304, 2, 4), image=32 * 32),
    "Qwen2.5-VL-3B": dict(repo="Qwen/Qwen2.5-VL-3B-Instruct",
                          lm=LM(2048, 36, 16, 2, 128, 11008, 151936, tied=True),
                          vit=ViT(**QWEN_VIT), image=37 * 37),
}
SHAPES = json.loads((HERE / "shapes.json").read_text())
# workload: (visual tokens per view, views, batch)
WORKLOADS = {"image": (37 * 37, 1, 1), "video": (16 * 16, 32, 8)}   # video: 64 frames of 448 x 448, in pairs


def head_rank_share(lm, rho):
    """Rank of a per-head projection (d x dh) that keeps a share rho of its parameters, over dh."""
    return rho * lm.d / (lm.d + lm.dh)


def cost(name, work, lm_bits=16, kv_bits=16, qkv=1.0, dense=1.0, keep=1.0, vis_kv_bits=None, latent=False):
    """Memory (GB), prefill (TMAC, one request) and bytes read per decoding step (GB, the batch).

    qkv: share of the Q, K and V parameters kept; dense: share of every LM matrix kept; keep: share
    of the visual tokens kept after the encoder; latent: K and V cached as their low-rank latents."""
    m = MODELS[name]
    lm, vit, p = m["lm"], m["vit"], SHAPES[m["repo"]]["params"]
    per_view, views, batch = WORKLOADS[work]
    nv = round(per_view * views * keep)
    n = nv + TEXT
    part = lm.parts()
    matrices = lm.L * ((part["Q"] + part["K"] + part["V"]) * qkv + part["O"] + part["FFN"]) * dense
    share = matrices / lm.params
    kv_values = lm.kv * (head_rank_share(lm, qkv) if latent else 1.0)
    kv = batch * kv_values * (nv * (vis_kv_bits or kv_bits) + (TEXT + OUT) * kv_bits) / 8
    weights = matrices * lm_bits / 8
    rest = (p["vision encoder"] + p["connector"] + p["embedding and head"]) * 2
    return {"memory": (weights + rest + kv) / 1e9,
            "prefill": (vit.macs(per_view, views) + lm.prefill(n, share)) / 1e12,
            "decode": (weights + lm.head * 2 + kv) / 1e9, "kv": kv / 1e9, "weights": (weights + lm.head * 2) / 1e9}


def bound(name, keep, nt=TEXT):
    """Speedup of the prefill, in MACs, when a share `keep` of the visual tokens passes the encoder."""
    m = MODELS[name]
    E, full = m["vit"].macs(m["image"]), m["lm"].prefill(m["image"] + nt)
    part = m["lm"].prefill(m["image"] * keep + nt)
    return (E + full) / (E + part), E / (E + full)


def main():
    for name, m in MODELS.items():
        lm, vit, p = m["lm"], m["vit"], SHAPES[m["repo"]]["params"]
        part = lm.parts()
        tot = sum(part.values())
        qkv = (part["Q"] + part["K"] + part["V"]) / tot
        s, e = bound(name, 1 / 9)
        print(f"{name}: LM matrices {lm.params/1e9:.3f}B (checkpoint {p['language model']/1e9:.3f}B), encoder "
              f"{vit.params/1e6:.0f}M run (checkpoint {p['vision encoder']/1e6:.0f}M)")
        print(f"   Q, K, V hold {qkv:.1%} of the LM matrices, the FFN {part['FFN']/tot:.1%}; halving Q, K, V "
              f"removes {qkv/2:.1%} of the LM, rank/head size {head_rank_share(lm, 0.5):.1%}")
        print(f"   KV per token {lm.kv*2/1024:.0f} KiB; image {m['image']} tokens, {m['image']*lm.kv*2/1e6:.0f} MB; "
              f"encoder share of the prefill {e:.1%}; keeping 1 in 9: at most {s:.2f}x, none: {bound(name, 0)[0]:.2f}x")
        W = (lm.params + lm.head) * 2
        print(f"   the 16-bit cache equals the weights read per step at {W/(lm.kv*2):,.0f} cached tokens "
              f"(16-bit weights), {(lm.params*0.5+lm.head*2)/(lm.kv*2):,.0f} (4-bit LM matrices)")
    print()
    base = {w: cost("Qwen2.5-VL-7B", w) for w in WORKLOADS}
    rows = [("16-bit model", {}), ("LM weights at 4 bits", dict(lm_bits=4)),
            ("LM weights and cache at 8 bits", dict(lm_bits=8, kv_bits=8)),
            ("Q, K, V at half their parameters, latent cache", dict(qkv=0.5, latent=True)),
            ("every LM matrix at half its parameters", dict(dense=0.5)),
            ("30% of the LM pruned", dict(dense=0.7)),
            ("1 visual token in 9 kept", dict(keep=1 / 9)),
            ("visual KV at 2 bits", dict(vis_kv_bits=2))]
    for label, kw in rows:
        out = [f"{label:48s}"]
        for w in WORKLOADS:
            c = cost("Qwen2.5-VL-7B", w, **kw)
            out += [f"{c[k]:8.2f} ({c[k]/base[w][k]:4.0%})" for k in ("memory", "prefill", "decode")]
        print(" ".join(out))
    out = [f"{'3B model of the family':48s}"]
    for w in WORKLOADS:
        c = cost("Qwen2.5-VL-3B", w)
        out += [f"{c[k]:8.2f} ({c[k]/base[w][k]:4.0%})" for k in ("memory", "prefill", "decode")]
    print(" ".join(out))
    for n in ("LLaVA-1.5-7B", "Qwen2.5-VL-7B"):
        for b in (1, 32):
            for bits in (16, 4):
                lm = MODELS[n]["lm"]
                kv = b * lm.kv * 2 * (MODELS[n]["image"] + TEXT + OUT) / 1e9
                w = (lm.params * bits / 8 + lm.head * 2) / 1e9
                print(f"{n} batch {b:2d} W{bits:2d}: weights {w:.2f} GB, cache {kv:.2f} GB, cache share {kv/(kv+w):.1%}")


if __name__ == "__main__":
    main()
