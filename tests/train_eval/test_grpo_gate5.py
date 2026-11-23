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


if __name__ == "__main__":
    unittest.main()
