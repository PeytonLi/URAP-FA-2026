"""CPU checks for V5 GRPO Gate 2 (docs/GRPO_DESIGN.md §11): the smoke-test verdict and the training rows."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train_eval"))

import grpo_train as gt  # noqa: E402

GOOD = {"kl": 0.0, "rewards/iat_reward/mean": 0.6, "frac_reward_zero_std": 0.1}


class VerdictTests(unittest.TestCase):
    def verdict(self, **change):
        return gt.summarize([{**GOOD, **change}] * gt.SMOKE_STEPS, gt.SMOKE_STEPS, 30.0, None)

    def test_pass_rules(self):
        self.assertTrue(self.verdict()["gate2_passed"])
        self.assertFalse(self.verdict(kl=0.01)["gate2_passed"])                        # reference is not V4
        self.assertFalse(self.verdict(**{"rewards/iat_reward/mean": 0.02})["gate2_passed"])  # format broken
        self.assertFalse(self.verdict(frac_reward_zero_std=0.5)["gate2_passed"])        # no learning signal
        short = gt.summarize([GOOD] * 5, gt.SMOKE_STEPS, 30.0, None)                    # crashed / out of time
        self.assertFalse(short["gate2_passed"])


@unittest.skipUnless(gt.TRAIN_JSONL.is_file(), "build the GRPO data first")
class RowTests(unittest.TestCase):
    def test_rows_are_race_blind_and_prompted_as_trained(self):
        rows = gt.train_rows()
        self.assertEqual(len(rows), 2400)
        self.assertFalse([r for r in rows if "race" in r or "race" in r["prompt"][0]["content"].lower().split()])
        self.assertTrue(all(len(r["images"]) == (1 if r["task"] == "iat" else 2) for r in rows))
        self.assertTrue(all(isinstance(r["prompt"][0]["content"], str) for r in rows))  # TRL adds images first


if __name__ == "__main__":
    unittest.main()
