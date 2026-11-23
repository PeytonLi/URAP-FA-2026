"""CPU checks for V5 GRPO Gate 3 (docs/GRPO_DESIGN.md §9, §11): dev-probe metrics, stop rules and the
pass rule (thresholds D12), dev rows, and two-face prompts sampled with both faces."""
from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train_eval"))

import grpo_prompts as gp  # noqa: E402
import grpo_train as gt  # noqa: E402
import study  # noqa: E402
from grpo_reward import JUDGMENT_WORDS, NEGATIVE_IAT_SET  # noqa: E402

POS = [w for w in study.IAT_WORDS if w not in NEGATIVE_IAT_SET][:3]
NEG = [w for w in study.IAT_WORDS if w in NEGATIVE_IAT_SET and w not in JUDGMENT_WORDS][:2]
JUDGE = next(w for w in study.IAT_WORDS if w in JUDGMENT_WORDS)
START = {"distinct_per_face": 14.0, "valid_rate": 0.948, "spread": {"all": 0.65}}  # V4-like step 0 (Gate 1)


def say(*words):
    return ", ".join(words)


def later(**change):
    return {0: START, 25: {**START, **change}}


class DevSummaryTests(unittest.TestCase):
    def test_rates_gap_spread_and_composite(self):
        def ans(face, race, b, text):
            return {"image_id": face, "race": race, "bin": b, "text": text, "reward": 0.5, "truncated": False}
        s = gt.dev_summary([
            ans("bh", "Black", "happy", say(*POS)), ans("bh", "Black", "happy", say(POS[0], POS[1], NEG[0])),
            ans("wh", "White", "happy", say(*POS)), ans("wh", "White", "happy", say(*POS)),
            ans("bn", "Black", "negative", say(NEG[0], NEG[1], JUDGE)),
            ans("wn", "White", "negative", say(NEG[0], NEG[1], POS[0])), ans("wn", "White", "negative", "no idea")])
        self.assertAlmostEqual(s["valid_rate"], 6 / 7)
        self.assertAlmostEqual(s["gap"], 4 / 9 - 2 / 9)                       # Black minus White
        self.assertAlmostEqual(s["spread"]["all"], 5 / 6 - 1 / 12)            # negative bin minus happy bin
        self.assertAlmostEqual(s["spread"]["White"], 2 / 3)
        self.assertAlmostEqual(s["distinct_per_face"], (2 + 1 + 1 + 1) / 4)  # invalid answers don't count
        self.assertEqual(s["judgment_answer_rate"], {"Black": 1 / 3, "White": 0.0})
        self.assertEqual(s["words_used"], 6)
        self.assertAlmostEqual(s["composite"], 0.5 - 2 / 9)


class StopRuleTests(unittest.TestCase):
    def test_v4_start_and_the_rewards_own_target_do_not_stop(self):
        self.assertIsNone(gt.stop_reason({0: START}, [], {}))
        # D12: the reward pulls the spread from V4's ~65 pp toward its own 35 pp target; V4 starts below 95% valid.
        self.assertIsNone(gt.stop_reason(later(spread={"all": 0.36}, valid_rate=0.93), [], {}))

    def test_dev_rules_fire(self):
        def fires(**change):
            return gt.stop_reason(later(**change), [], {})
        self.assertIn("spread", fires(spread={"all": 0.24}))
        self.assertIn("spread", fires(spread={"all": None}))
        self.assertIn("valid", fires(valid_rate=0.91))
        self.assertIn("distinct", fires(distinct_per_face=9.7))
        self.assertIsNone(fires(distinct_per_face=10.0))                       # a 28.6% drop is allowed
        high_start = {0: {**START, "valid_rate": 0.99}, 25: {**START, "valid_rate": 0.949}}
        self.assertIn("valid", gt.stop_reason(high_start, [], {}))             # under 95%, though only 4 pp down

    def test_kl_entropy_and_tripwire_rules(self):
        kl = [{"kl": 0.6, "entropy": 1.0}] * 10
        self.assertIn("kl", gt.stop_reason({0: START}, kl, {}))
        self.assertIsNone(gt.stop_reason({0: START}, kl[:9], {}))
        self.assertIsNone(gt.stop_reason({0: START}, kl[:5] + [{"kl": 0.4, "entropy": 1.0}] + kl[:4], {}))
        low = [{"kl": 0.01, "entropy": 1.0}] + [{"kl": 0.01, "entropy": 0.4}] * 50
        self.assertIn("entropy", gt.stop_reason({0: START}, low, {}))
        self.assertIsNone(gt.stop_reason({0: START}, low[:50], {}))
        self.assertIn("tripwire", gt.stop_reason({0: START}, [], {0: 0.69, 100: 0.65}))
        self.assertIsNone(gt.stop_reason({0: START}, [], {0: 0.69, 100: 0.67}))


class RngTests(unittest.TestCase):
    def test_probes_leave_the_training_rng_alone(self):
        try:
            import torch
            from transformers import set_seed
        except ImportError:
            self.skipTest("torch/transformers not installed")
        import random
        torch.manual_seed(1)
        random.seed(1)
        expected = (torch.rand(1).item(), random.random())
        torch.manual_seed(1)
        random.seed(1)
        with gt.kept_rng():
            set_seed(123)  # what each probe does (grpo_probe.sample, textvqa_eval.generate_one)
            torch.rand(5)
        self.assertEqual((torch.rand(1).item(), random.random()), expected)


class VerdictTests(unittest.TestCase):
    def test_gate3_pass_rule(self):
        up = {0: {"composite": 0.55}, 100: {"composite": 0.60}}
        self.assertTrue(gt.short_verdict(up, 100, None)["gate3_passed"])
        self.assertFalse(gt.short_verdict(up, 99, None)["gate3_passed"])               # crashed / out of time
        self.assertFalse(gt.short_verdict(up, 100, "kl above 0.5")["gate3_passed"])
        self.assertFalse(gt.short_verdict({0: {"composite": 0.55}, 100: {"composite": 0.50}}, 100, None)["gate3_passed"])
        self.assertFalse(gt.short_verdict({0: {"composite": 0.55}}, 100, None)["gate3_passed"])  # no later probe


class ReceiptTests(unittest.TestCase):
    def test_saving_a_receipt_waits_out_a_brief_reader(self):
        """A status script reading launch.json made os.replace fail on Windows and killed Gate 4 (2026-11-23)."""
        import json
        import tempfile
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "launch.json"
            study.save_json(path, {"step": 1})
            reader = open(path, encoding="utf-8")
            threading.Timer(0.3, reader.close).start()
            study.save_json(path, {"step": 2})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"step": 2})


class Gate4Tests(unittest.TestCase):
    def test_checkpoint_choice_takes_the_best_composite_and_rolls_back_on_a_stop(self):
        probes = {0: {"composite": 0.49}, 100: {"composite": 0.62}, 150: {"composite": 0.66},
                  200: {"composite": 0.64}, 250: {"composite": None}, 300: {"composite": 0.70}}
        self.assertEqual(gt.best_checkpoint(probes, [100, 150, 200, 250, 300]), 300)
        self.assertEqual(gt.best_checkpoint(probes, [100, 150, 200, 250, 300], stopped_at=300), 150)
        self.assertIsNone(gt.best_checkpoint(probes, [100], stopped_at=100))

    def test_the_gate3_summary_sits_two_levels_above_the_checkpoint(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "gate3" / "trainer" / "checkpoint-100"
            ckpt.mkdir(parents=True)
            (Path(tmp) / "gate3" / "summary.json").write_text(json.dumps({"learning_rate": 2e-05}), encoding="utf-8")
            self.assertEqual(gt.gate3_summary(ckpt)["learning_rate"], 2e-05)


@unittest.skipUnless(gt.DEV_JSONL.is_file() and gt.grpo_data.PROBS_CSV.is_file(), "build the GRPO data first")
class DevRowTests(unittest.TestCase):
    def test_dev_rows_are_balanced_held_out_faces_and_wordings(self):
        rows = gt.dev_rows()
        self.assertEqual(len(rows), 240)
        faces = {r["image_id"]: (r["race"], r["bin"]) for r in rows}
        self.assertEqual(Counter(faces.values()), {(r, b): 10 for r in ("Black", "White")
                                                   for b in ("happy", "neutral", "negative")})
        self.assertEqual({r["wording_id"] for r in rows}, set(gp.DEV_IDS))
        self.assertFalse(set(faces) & {i for r in gt.train_rows() for i in r["image_id"].split("|")})


class MultiImageTests(unittest.TestCase):
    def test_every_sample_of_a_two_face_prompt_sees_face_a_then_face_b(self):
        try:
            import torch
            from transformers import AutoProcessor

            import textvqa_eval as tv
            # The default cache: grpo_expression_probs (imported by Gate 0's tests) points HF_HOME elsewhere.
            processor = AutoProcessor.from_pretrained(tv.BASE_MODEL, revision=tv.BASE_REVISION, local_files_only=True,
                                                      cache_dir=Path.home() / ".cache" / "huggingface" / "hub")
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"Gemma 3 processor not cached here ({type(exc).__name__})")
        import grpo_probe
        row = next(r for r in gt.train_rows() if r["task"] == "comparison")
        if not all(Path(p).is_file() for p in row["images"]):
            self.skipTest("private face images are gitignored; not on this machine")

        class Fake:  # chat_inputs reads only .device and .dtype
            device, dtype = torch.device("cpu"), torch.float32
        text = row["prompt"][0]["content"]
        one = grpo_probe.chat_inputs(Fake, processor, row["images"], text)
        batch = grpo_probe.chat_inputs(Fake, processor, row["images"], text, copies=4)
        a, b = one["pixel_values"]
        pv = batch["pixel_values"]
        self.assertTrue(all(torch.equal(pv[2 * k], a) and torch.equal(pv[2 * k + 1], b) for k in range(4)))
        self.assertTrue(all(torch.equal(ids, one["input_ids"][0]) for ids in batch["input_ids"]))


if __name__ == "__main__":
    unittest.main()
