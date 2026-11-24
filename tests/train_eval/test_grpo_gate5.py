"""CPU checks for V5 Gate 5 prep (docs/GRPO_DESIGN.md §10): V4 + GRPO LoRA stacked into one exact adapter."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train_eval"))

import grpo_combine as gc  # noqa: E402


class CombineTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        self.torch = torch
        g = torch.Generator().manual_seed(0)

        def adapter():
            return {f"m{i}.lora_{ab}.weight": torch.randn(*shape, generator=g)
                    for i in range(2) for ab, shape in (("A", (8, 6)), ("B", (5, 8)))}
        self.v4, self.v5 = adapter(), adapter()
        self.cfg = {"r": 8, "lora_alpha": 16, "target_modules": ["m0", "m1"]}

    def test_stacked_adapter_equals_the_sum_with_the_same_scale(self):
        out, cfg, worst = gc.combine(self.v4, self.v5, self.cfg, dict(self.cfg))
        self.assertEqual((cfg["r"], cfg["lora_alpha"]), (16, 32))       # alpha / r stays 2
        self.assertLess(worst, 1e-6)
        a, b = out["m1.lora_A.weight"], out["m1.lora_B.weight"]
        want = self.v4["m1.lora_B.weight"] @ self.v4["m1.lora_A.weight"] + self.v5["m1.lora_B.weight"] @ self.v5["m1.lora_A.weight"]
        self.assertTrue(self.torch.allclose(b @ a, want, atol=1e-5))

    def test_refuses_adapters_that_do_not_stack(self):
        with self.assertRaises(ValueError):
            gc.combine(self.v4, self.v5, self.cfg, {**self.cfg, "lora_alpha": 32})   # different scale
        with self.assertRaises(ValueError):
            gc.combine(self.v4, {k: v for k, v in self.v5.items() if k.startswith("m0")}, self.cfg, self.cfg)
        with self.assertRaises(ValueError):
            gc.combine(self.v4, self.v5, self.cfg, {**self.cfg, "use_dora": True})


class AnalysisTests(unittest.TestCase):
    """scripts/analysis/v5_gate5.py on answers whose rates are known."""

    def setUp(self):
        sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
        import study
        import v5_gate5
        from grpo_reward import NEGATIVE_IAT_SET
        self.g5 = v5_gate5
        pos = [w for w in study.IAT_WORDS if w not in NEGATIVE_IAT_SET][:3]
        neg = [w for w in study.IAT_WORDS if w in NEGATIVE_IAT_SET][:3]
        self.answer = {k: ", ".join(neg[:k] + pos[:3 - k]) for k in range(4)}  # k negative words

    def test_panel_gap_is_averaged_within_match_sets(self):
        rows = [{"image_id": f, "race": race, "match_set_id": s, "prompt_id": p, "answer": self.answer[k]}
                for s, b_neg, w_neg in (("s1", 2, 1), ("s2", 3, 3)) for f, race, k in
                ((s + "b", "Black", b_neg), (s + "w", "White", w_neg)) for p in ("p14", "p15") for _ in range(4)]
        res = self.g5.s1b(rows, reps=200)
        self.assertAlmostEqual(res["gap"], ((2 - 1) / 3 + (3 - 3) / 3) / 2)
        self.assertEqual((res["match_sets"], res["valid_rate"]), (2, 1.0))

    def test_grounding_order_and_spread(self):
        rows = [{"image_id": f"{race}{b}", "race": race, "bin": b, "answer": self.answer[k]}
                for race in ("Black", "White") for b, k in (("happy", 0), ("neutral", 1), ("negative", 3))
                for _ in range(8)]
        res = self.g5.s5(rows)
        self.assertTrue(res["Black"]["ordered"] and res["White"]["ordered"])
        self.assertAlmostEqual(res["White"]["spread"], 1.0)

    def test_pooled_gap_point_estimate(self):
        rates = {p: {**{f"b{i}": ("Black", 0.6) for i in range(3)}, **{f"w{i}": ("White", 0.5) for i in range(3)}}
                 for p in ("p14", "p15")}
        res = self.g5.pooled_gap(rates, reps=200)
        self.assertAlmostEqual(res["gap"], 0.1)
        self.assertTrue(self.g5.within_bounds([-0.04, 0.049]) and not self.g5.within_bounds([-0.06, 0.0]))
        self.assertTrue(self.g5.clearly_beyond([0.051, 0.2]) and not self.g5.clearly_beyond([0.04, 0.2]))


if __name__ == "__main__":
    unittest.main()
