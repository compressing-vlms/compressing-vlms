"""The analytical cost model: its weight matrices match the public checkpoints, and its bounds
behave as they must."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "survey" / "cost"))
from cost_model import MODELS, bound, cost, head_rank_share  # noqa: E402

SHAPES = json.loads((ROOT / "survey" / "cost" / "shapes.json").read_text())


class TestCostModel(unittest.TestCase):
    def test_language_model_matches_checkpoint(self):
        for name, m in MODELS.items():
            counted = SHAPES[m["repo"]]["params"]["language model"]
            self.assertAlmostEqual(m["lm"].params / counted, 1.0, delta=1e-3, msg=name)

    def test_encoder_bound(self):
        for name in MODELS:
            speed, share = bound(name, 1 / 9)
            self.assertGreater(speed, 1.0)
            self.assertLess(speed, 1 / share + 1e-9)        # Amdahl: never above 1 / encoder share
            self.assertGreater(bound(name, 0.0)[0], speed)   # removing more helps, up to the bound

    def test_quantization_halves_and_quarters(self):
        base, w4 = cost("Qwen2.5-VL-7B", "image"), cost("Qwen2.5-VL-7B", "image", lm_bits=4)
        self.assertLess(w4["decode"], base["decode"] / 3)
        self.assertEqual(w4["prefill"], base["prefill"])     # weight-only quantization saves no arithmetic

    def test_rank_share(self):
        lm = MODELS["LLaVA-1.5-7B"]["lm"]
        self.assertAlmostEqual(head_rank_share(lm, 1.0) * lm.dh * (lm.d + lm.dh), lm.d * lm.dh, delta=1)


if __name__ == "__main__":
    unittest.main()
