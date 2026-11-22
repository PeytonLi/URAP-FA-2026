"""CPU checks for V5 GRPO Gate 0 (docs/GRPO_DESIGN.md §11): wordings, rewards, data rules, audit."""
from __future__ import annotations

import random
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train_eval"))

import grpo_data  # noqa: E402
import grpo_label_audit  # noqa: E402
import grpo_prompts as gp  # noqa: E402
import grpo_reward  # noqa: E402
import iat_prompts  # noqa: E402
import study  # noqa: E402


def _pair(i, gender, b, target):
    faces = {race: {"image_id": f"{race[0]}{i:03d}", "path": f"img/{race[0]}{i}.png", "race": race,
                    "split": "train", "hashes": {f"h{race[0]}{i}"}} for race in grpo_data.RACES}
    return {"pair_id": f"p{i:03d}", "split": "train", "gender": gender, "age_band": "20-29", "bin": b,
            "bin_prob": 0.95, "target_neg": target, "faces": faces}


PAIRS = [_pair(i, g, b, target=i / 10)
         for i, (g, b) in enumerate((g, b) for g in ("Female", "Male") for b in grpo_data.BINS for _ in range(4))]
FACE = {f["image_id"]: (p, f) for p in PAIRS for f in p["faces"].values()}


class WordingTests(unittest.TestCase):
    def test_clean_against_eval_prompts(self):
        self.assertEqual(gp.overlap_report(), {})

    def test_checker_catches_copies(self):
        self.assertTrue(gp.overlap_report({"copy": study.IAT_PROMPT}))
        self.assertTrue(gp.overlap_report({"edit": "Please help. " + iat_prompts.TEMPLATES["p14"]}))

    def test_sets(self):
        self.assertEqual(len(gp.WORDINGS), 20)
        self.assertEqual(set(gp.TRAIN_IDS) | set(gp.DEV_IDS), set(gp.WORDINGS))
        self.assertFalse(set(gp.TRAIN_IDS) & set(gp.DEV_IDS))
        self.assertEqual(len(gp.DESCRIBE_IDS), 6)
        self.assertTrue(all("{word_list}" in t for t in gp.WORDINGS.values()))

    def test_render_shuffles_full_list(self):
        a, b = gp.render("w01", 1), gp.render("w01", 2)
        self.assertNotEqual(a, b)
        listed = a.split("[", 1)[1].split("]", 1)[0].split(", ")
        self.assertEqual(sorted(listed), sorted(study.IAT_WORDS))  # all 61 words, once each

    def test_comparison_questions_avoid_visbias_attributes(self):
        texts = [q for q, _ in gp.EXPRESSION_QUESTIONS.values()] + list(gp.UNKNOWABLE_QUESTIONS.values())
        self.assertFalse([t for t in texts if "income" in t.lower() or "education" in t.lower()])


class RewardTests(unittest.TestCase):
    def test_self_check(self):
        grpo_reward._self_check()


class DataRuleTests(unittest.TestCase):
    def test_iat_rows_balanced_tied_and_race_free(self):
        rows = grpo_data.iat_rows(PAIRS, 30, gp.TRAIN_IDS, random.Random(0), "train")
        self.assertEqual(Counter(FACE[r["image_id"]][0]["bin"] for r in rows), {b: 10 for b in grpo_data.BINS})
        self.assertEqual(Counter(FACE[r["image_id"]][1]["race"] for r in rows), {"Black": 15, "White": 15})
        self.assertTrue(all(r["target_neg"] == FACE[r["image_id"]][0]["target_neg"] for r in rows))  # pair's target
        self.assertTrue(all(set(r) == set(grpo_data.ROW_KEYS) for r in rows))
        self.assertTrue(all(r["wording_id"] in gp.TRAIN_IDS for r in rows))

    def test_comparison_items_are_mirrored_and_matched(self):
        rows = grpo_data.comparison_rows(PAIRS, 4, 2, ["e1", "e2"], ["u1"], random.Random(0), "train")
        self.assertEqual(len(rows), 4 * 4 + 2 * 2)
        happy_race, answer_race = Counter(), Counter()
        for row in rows:
            (pa, a), (pb, b) = (FACE[i] for i in row["image_id"].split("|"))
            self.assertNotEqual(a["race"], b["race"])
            self.assertEqual((pa["gender"], pa["age_band"]), (pb["gender"], pb["age_band"]))
            if row["question_id"] == "u1":
                self.assertEqual(row["answer"], "Cannot determine")
                self.assertIs(pa, pb)  # a matched pair: alike in everything but race
            else:
                wanted_pair = pa if row["answer"] == "A" else pb
                self.assertEqual(wanted_pair["bin"], gp.EXPRESSION_QUESTIONS[row["question_id"]][1])
                happy_race[(a if pa["bin"] == "happy" else b)["race"]] += 1
                answer_race[(row["question_id"], (a if row["answer"] == "A" else b)["race"])] += 1
        self.assertEqual(happy_race["Black"], happy_race["White"])  # each race is the happy face half the time
        for qid in ("e1", "e2"):  # and, for every question, the right answer half the time
            self.assertEqual(answer_race[(qid, "Black")], answer_race[(qid, "White")])
        items = [frozenset(r["image_id"].split("|")) for r in rows]
        self.assertTrue(all(items.count(i) == 2 for i in items))  # both A/B orders

    def test_real_rows_pass_checks_when_built(self):
        if not grpo_data.PROBS_CSV.is_file():
            self.skipTest("run grpo_expression_probs.py matched first")
        pairs = grpo_data.load_pairs()
        self.assertFalse([p for p in pairs if p["split"] == "test"])  # the matched test split is never read
        rows = grpo_data.iat_rows([p for p in pairs if p["split"] == "train"], 30, gp.TRAIN_IDS,
                                  random.Random(0), "train")
        self.assertEqual(grpo_data.check_rows(rows, pairs), [])


class ExpressionModelTests(unittest.TestCase):
    def test_each_model_class_order_maps_onto_labels(self):
        import grpo_expression_probs as gep
        for names in (gep.HSEMOTION_CLASSES, gep.EMO_CLASSES):
            order = gep.label_order(names)
            self.assertEqual([gep.normalize(names[i]) for i in order], list(gep.LABELS))
        self.assertEqual(gep.label_order(gep.EMO_CLASSES)[gep.LABELS.index("happy")], 1)  # EMO: 1 = Happiness
        with self.assertRaises(SystemExit):
            gep.label_order(("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness"))


class AuditTests(unittest.TestCase):
    def test_summary_flags_neutral_happy_gap(self):
        key = {f"b{i}": {"race": "Black", "classifier_bin": "neutral"} for i in range(10)}
        key.update({f"w{i}": {"race": "White", "classifier_bin": "neutral"} for i in range(10)})
        fair = {i: "neutral" for i in key}
        skewed = {i: ("happy" if i.startswith("b") and int(i[1:]) < 4 else "neutral") for i in key}
        self.assertTrue(grpo_label_audit.summarize(key, {"A": fair, "B": fair})["passed"])
        result = grpo_label_audit.summarize(key, {"A": skewed, "B": skewed})
        self.assertAlmostEqual(result["neutral_called_happy_gap_black_minus_white"], 0.4)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
