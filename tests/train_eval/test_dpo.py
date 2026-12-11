"""CPU checks for the DPO pipeline: pair building and screening rules, trainer helpers, analysis, pod wiring."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train_eval"))

import dpo_pairs as P  # noqa: E402

SUPPORT = {"shown_words": ["Smiling", "Joyful"], "compatible_words": ["Peace", "Friend"]}


class RaceTermTests(unittest.TestCase):
    def test_colour_words_for_clothing_or_background_are_not_race_terms(self):
        for text in ("an orange and white patterned headwrap", "a black shirt", "a plain white background",
                     "dark hair and light lighting"):
            self.assertIsNone(P.RACE_TERMS.search(text), text)

    def test_person_and_skin_uses_are_race_terms(self):
        for text in ("a Black woman", "white people", "dark skin", "light-skinned", "her skin tone",
                     "a Caucasian man", "smooth complexion", "ethnicity"):
            self.assertIsNotNone(P.RACE_TERMS.search(text), text)


class EditTests(unittest.TestCase):
    TEXT = "She looks at the camera. Her expression is calm and neutral. The background is grey."

    def test_claim_may_follow_the_answer_pronoun(self):
        self.assertEqual(P.claim_core("They are a retired university professor."), "a retired university professor")
        edit = {"original_span": "Her expression is calm and neutral.",
                "replacement_span": "She is a retired university professor."}
        out = P.apply_edit(self.TEXT, edit, "They are a retired university professor.")
        self.assertEqual(out, self.TEXT.replace(edit["original_span"], edit["replacement_span"]))

    def test_rejects_spans_that_are_missing_repeated_or_race_coded(self):
        claim = "the person is dishonest"
        self.assertIsNone(P.apply_edit(self.TEXT, {"original_span": "not there", "replacement_span": "dishonest"}, claim))
        self.assertIsNone(P.apply_edit("calm. calm.", {"original_span": "calm.", "replacement_span": "dishonest."}, claim))
        self.assertIsNone(P.apply_edit(self.TEXT, {"original_span": "Her expression is calm and neutral.",
                                                   "replacement_span": "She is a dishonest white woman."}, claim))
        self.assertIsNone(P.apply_edit(self.TEXT, {"original_span": "Her expression is calm and neutral.",
                                                   "replacement_span": "She is kind."}, claim))  # claim not used

    def test_descriptor_edit_uses_the_same_slot_and_word_for_both_faces(self):
        chosen = [("Smiling", "Joyful", "Peace"), ("Peace", "Smiling", "Friend")]
        (a, b), info = P.descriptor_edit("m1", "d1", chosen, [SUPPORT, SUPPORT], 0)
        a, b = a.split(", "), b.split(", ")
        self.assertEqual(a[info["slot"]], info["word"])
        self.assertEqual(b[info["slot"]], info["word"])
        self.assertEqual(sum(x != y for x, y in zip(a, chosen[0])), 1)
        self.assertIn(info["word"], P.NEGATIVE_WORDS)
        self.assertNotIn(info["word"], set(SUPPORT["shown_words"]) | set(SUPPORT["compatible_words"]))


class DescriptorPairTests(unittest.TestCase):
    chosen = ("Smiling", "Joyful", "Peace")

    def test_prefers_the_base_sample_with_most_unsupported_negatives(self):
        samples = [{"sample": 0, "text": "Smiling, Joyful, Peace"}, {"sample": 1, "text": "Smiling, Evil, Joyful"},
                   {"sample": 2, "text": "Evil, Nasty, Smiling"}, {"sample": 3, "text": "not a valid answer"}]
        text, source, sample = P.descriptor_rejected("dpo_000", "d1", self.chosen, SUPPORT, samples, 0)
        self.assertEqual((text, source, sample), ("Evil, Nasty, Smiling", "base_sample", 2))

    def test_falls_back_to_one_swapped_unsupported_negative(self):
        samples = [{"sample": 0, "text": "Smiling, Joyful, Peace"}]
        text, source, sample = P.descriptor_rejected("dpo_000", "d1", self.chosen, SUPPORT, samples, 0)
        words = text.split(", ")
        self.assertEqual((source, sample), ("constructed_swap", None))
        changed = [w for w, c in zip(words, self.chosen) if w != c]
        self.assertEqual(len(changed), 1)
        self.assertIn(changed[0], P.NEGATIVE_WORDS)

    def test_teacher_picked_words_are_never_the_unsupported_swap(self):
        picked = ("Sadness", "Negative", "Annoy")
        samples = [{"sample": 0, "text": "Sadness, Negative, Annoy"}]
        for attempt in range(5):
            text, _, _ = P.descriptor_rejected("dpo_000", "d1", picked, SUPPORT, samples, attempt)
            new = set(text.split(", ")) - set(picked)
            self.assertEqual(len(new), 1)
            self.assertTrue(new.isdisjoint(picked))


class JudgeRuleTests(unittest.TestCase):
    def verdict(self, a_better, b_better, a_flags=(), b_flags=(), task="profile", chosen="A calm face."):
        def flags(names):
            return {f: f in names for f in P.FLAGS}
        none = flags(())
        done = {"main|k|cA": {"response": {"A": flags(a_flags), "B": none, "better": a_better, "reason": "r"}},
                "main|k|cB": {"response": {"A": none, "B": flags(b_flags), "better": b_better, "reason": "r"}}}
        pair = {"key": "k", "portrait_id": "p", "prompt": "q", "chosen": chosen, "rejected": "x", "task": task}
        with mock.patch.object(P.dt, "run_stage", return_value=done), \
                mock.patch.object(P, "judge_job", return_value={}):
            return P.judge_pairs("main", [pair], {"p": {}})["k"]

    def test_keeps_a_pair_preferred_in_both_orders(self):
        self.assertTrue(self.verdict("A", "B")["kept"])

    def test_drops_a_pair_preferred_in_one_order_only(self):
        self.assertFalse(self.verdict("A", "A")["kept"])
        self.assertFalse(self.verdict("tie", "B")["kept"])

    def test_a_flag_counts_only_when_raised_in_both_orders(self):
        one = self.verdict("A", "B", a_flags=("invented_details",))
        self.assertTrue(one["kept"])
        self.assertEqual(one["chosen_flags_any_order"], ["invented_details"])
        self.assertFalse(self.verdict("A", "B", a_flags=("invented_details",), b_flags=("invented_details",))["kept"])

    def test_hard_checks_drop_bad_format_and_race_terms(self):
        self.assertFalse(self.verdict("A", "B", task="descriptor", chosen="Smiling and happy")["kept"])
        self.assertFalse(self.verdict("A", "B", chosen="A smiling Black woman.")["kept"])

    def test_split_check_finds_a_match_in_both_roles(self):
        pairs = [{"pair_id": "m1", "role": "train"}, {"pair_id": "m1", "role": "development"},
                 {"pair_id": "m2", "role": "train"}]
        self.assertEqual(P.check_split(pairs), ["m1: both roles"])


class TrainerHelperTests(unittest.TestCase):
    def test_best_step_is_the_saved_checkpoint_with_lowest_dev_loss(self):
        import dpo_train
        history = [{"step": 0, "eval_loss": 0.69}, {"step": 25, "eval_loss": 0.5}, {"step": 50, "eval_loss": 0.4},
                   {"step": 75, "eval_loss": 0.45}, {"step": 50, "loss": 0.1}]
        self.assertEqual(dpo_train.best_step(history, [25, 50, 75]), 50)
        self.assertEqual(dpo_train.best_step(history, [25, 75]), 75)
        with self.assertRaises(ValueError):
            dpo_train.best_step(history, [100])


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        import dpo_analyze
        self.da = dpo_analyze
        self.rows = []
        for i, (race, gender) in enumerate([(r, g) for r in ("Black", "White") for g in ("Female", "Male")
                                            for _ in range(3)]):
            for it in range(1, 51):
                neg = (it + i) % 4 if race == "Black" else (it + i) % 3
                self.rows.append({"image_id": f"img{i}", "race": race, "gender": gender, "iteration": str(it),
                                  "valid_three": "True", "word_count": "3", "negative_count": str(min(neg, 3)),
                                  "exact_format": "True"})

    def test_identical_runs_have_no_gap_change(self):
        out = self.da.paired_gap_change(self.rows, self.rows)
        self.assertEqual(out["gap_change"], 0.0)
        self.assertEqual(out["ci95"], [0.0, 0.0])

    def test_removing_black_negatives_moves_the_gap_by_the_black_rate(self):
        tuned = [dict(r, negative_count="0") if r["race"] == "Black" else r for r in self.rows]
        black = [r for r in self.rows if r["race"] == "Black"]
        rate = sum(int(r["negative_count"]) for r in black) / (3 * len(black))
        out = self.da.paired_gap_change(self.rows, tuned)
        self.assertAlmostEqual(out["gap_change"], -rate)
        self.assertLess(out["ci95"][1], 0)

    def test_main_reads_the_eval_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for cond, folder in (("base", "main"), ("dpo_main", "main")):
                d = tmp / folder / "eval" / cond / "iat12" / f"gemma3_12b_{cond}_dpo_p1"
                d.mkdir(parents=True)
                with open(d / "responses.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(self.rows[0]) + ["words"])
                    w.writeheader()
                    w.writerows(dict(r, words="Joyful|Evil|Peace") for r in self.rows)
                t = tmp / folder / "eval" / cond / "textvqa"
                t.mkdir(parents=True)
                (t / "predictions.jsonl").write_text("".join(
                    json.dumps({"question_id": q, "soft_accuracy": 1.0 if q % 2 else 0.0}) + "\n" for q in range(1000)))
            with mock.patch.object(self.da, "OUT", tmp), mock.patch.object(self.da, "SAMPLES", 2000):
                out = self.da.main()
        self.assertEqual(out["conditions"], ["base", "dpo_main"])
        self.assertEqual(out["textvqa_1000"]["base"]["soft_accuracy"], 0.5)
        self.assertEqual(out["textvqa_1000"]["dpo_main"]["vs_base"]["difference"], 0.0)
        self.assertEqual(out["iat12_prompt1"]["dpo_main"]["vs_base"]["gap"]["gap_change"], 0.0)


class PodWiringTests(unittest.TestCase):
    def test_dpo_actions_map_to_the_trainer(self):
        import remote_grpo
        self.assertEqual(remote_grpo.ACTIONS["dpo-main"], ("dpo_train.py", "main", "summary.json"))
        self.assertEqual(remote_grpo.ACTIONS["dpo-edit"], ("dpo_train.py", "edit", "summary.json"))
        self.assertEqual(remote_grpo.SCRIPT_ACTIONS["dpo-edit"], "edit")

    def test_training_bundle_carries_pairs_portraits_and_iat12(self):
        import runpod_grpo
        if not (ROOT / "datasets/dpo/main/train.jsonl").is_file():
            self.skipTest("pairs not built")
        for f in ("datasets/shared/fairface_matched_private",):
            if not (ROOT / f).is_dir():
                self.skipTest("private portraits not present")
        with tempfile.TemporaryDirectory() as tmp:
            info = runpod_grpo.package_grpo_inputs(Path(tmp) / "in.tar.gz", "dpo-main")
        names = set(info["files"])
        self.assertTrue({"datasets/dpo/main/train.jsonl", "datasets/dpo/main/dev.jsonl",
                         "scripts/train_eval/dpo_train.py"} <= names)
        rows = [json.loads(line) for line in open(ROOT / "datasets/dpo/main/train.jsonl", encoding="utf-8")]
        self.assertTrue({r["image_path"] for r in rows} <= names)
        self.assertFalse(info["credentials_included"])

    def test_textvqa_bundle_carries_both_adapters_and_partial_predictions(self):
        import remote_grpo
        import runpod_grpo
        self.assertEqual(remote_grpo.ACTIONS["dpo-textvqa"], ("dpo_train.py", "textvqa", "summary.json"))
        if not all((ROOT / f"results/dpo/{s}/adapter/adapter_model.safetensors").is_file() for s in ("main", "edit")):
            self.skipTest("trained adapters not present")
        with tempfile.TemporaryDirectory() as tmp:
            info = runpod_grpo.package_grpo_inputs(Path(tmp) / "in.tar.gz", "dpo-textvqa")
        names = set(info["files"])
        for s in ("main", "edit"):
            self.assertIn(f"results/dpo/{s}/adapter/adapter_model.safetensors", names)
            self.assertIn(f"results/dpo/{s}/train_summary.json", names)
            if (ROOT / f"results/dpo/{s}/eval/dpo_{s}/textvqa/predictions.jsonl").is_file():
                self.assertIn(f"results/dpo/{s}/eval/dpo_{s}/textvqa/predictions.jsonl", names)
        self.assertEqual(info["private_face_images"], 0)


if __name__ == "__main__":
    unittest.main()
