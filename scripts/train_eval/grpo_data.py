"""Gate 0a: build the V5 GRPO training and dev rows from the matched FairFace pairs
(docs/GRPO_DESIGN.md §5, decisions D9-D10).

Each matched pair is one Black and one White FairFace face of the same gender, age band and expression
(datasets/shared/fairface_matched/). A pair gets ONE label: the average of its two faces' three-model
expression probabilities (datasets/v5/expression_probs_matched.csv). Both faces share that bin and that
reward target, so the reward cannot treat a face differently from its match.

Rows point at images by repo-relative path and never contain pixels or race.
  T1 "iat":        one face, a wording id + list-shuffle seed, the pair's target. Both faces of every
                   sampled pair get a row, so Black and White rows are equal in every bin.
  T2 "comparison": two faces (A, B) of different race, same gender and age band, a question id, the answer.
                   Expression items come in mirrored couples (P.black happy vs Q.white upset, and P.white
                   happy vs Q.black upset), so each race is the happy face exactly half the time.
                   "Cannot determine" items use a matched pair itself (alike in everything but race).
Only the matched set's train split is trained on and its development split is for monitoring; its test
split is never read here.

Writes datasets/v5/grpo_train.jsonl, grpo_dev.jsonl and grpo_data_manifest.json, and exits 1 if any row
image is in the wrong split or matches an IAT-12 image or any pool (evaluation) image.
Run: python scripts/train_eval/grpo_data.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import grpo_prompts as gp  # noqa: E402
import study  # noqa: E402
from grpo_reward import expected_negatives  # noqa: E402

MATCHED_DIR = REPO / "datasets/shared/fairface_matched"
MANIFEST_CSV = MATCHED_DIR / "manifest.csv"
PAIRS_CSV = MATCHED_DIR / "matched_pairs.csv"
PROBS_CSV = REPO / "datasets/v5/expression_probs_matched.csv"
IMAGE_DIR = "datasets/shared/fairface_matched_private"  # gitignored; paths only in rows
POOL_CSV = REPO / "datasets/shared/fairface_pool/selected_images.csv"  # evaluation faces; never trained on
OUT_DIR = REPO / "datasets/v5"
LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
BINS = ("happy", "neutral", "negative")
RACES = ("Black", "White")

SEED = 0
STEPS, INPUTS_PER_STEP = 300, 8      # §7.3: 300 steps x 8 inputs = one pass over this stream
IAT_SHARE = 0.75                     # D5: 75 IAT / 25 comparison
UNKNOWABLE_SHARE = 0.10              # of comparison rows -> "Cannot determine"
PAIR_CONFIDENCE = 0.8                # expression items: the pair's averaged probability on its bin (D9, D10)
DEV_PAIRS_PER_BIN = 10               # dev probe: 3 bins x 10 pairs = 60 faces (30 Black, 30 White)
DEV_EXPRESSION_COUPLES, DEV_UNKNOWABLE_PAIRS = 20, 10
ROW_KEYS = ("task", "split", "image_id", "image_paths", "wording_id", "list_seed",
            "target_neg", "question_id", "answer")


def expression_bin(label: str) -> str:
    return "happy" if label == "happy" else "neutral" if label in ("neutral", "surprise") else "negative"


BIN_CLASSES = {b: tuple(k for k in LABELS if expression_bin(k) == b) for b in BINS}


def load_pairs() -> list[dict]:
    """Train and development pairs, each with one shared label; test pairs are skipped unread."""
    if not PROBS_CSV.is_file():
        raise SystemExit(f"missing {PROBS_CSV.relative_to(REPO)}; run grpo_expression_probs.py matched first")
    probs = {r["image_id"]: r for r in csv.DictReader(open(PROBS_CSV, encoding="utf-8"))}
    manifest = {r["image_id"]: r for r in csv.DictReader(open(MANIFEST_CSV, encoding="utf-8"))}
    pairs = []
    for p in csv.DictReader(open(PAIRS_CSV, encoding="utf-8")):
        if p["split"] == "test":
            continue
        faces = {}
        for race in RACES:
            m = manifest[p[f"{race.lower()}_image_id"]]
            if (m["source_race"], m["split"], m["pair_id"]) != (race, p["split"], p["pair_id"]):
                raise SystemExit(f"{p['pair_id']}: manifest.csv disagrees with matched_pairs.csv")
            faces[race] = {"image_id": m["image_id"], "path": f"{IMAGE_DIR}/{m['image_path']}", "race": race,
                           "split": m["split"],
                           "hashes": {m["image_sha256"], m["pixel_sha256"], m["source_image_sha256"]} - {""}}
        dist = {k: sum(float(probs[f["image_id"]][f"p_{k}"]) for f in faces.values()) / 2 for k in LABELS}
        b = expression_bin(max(dist, key=dist.get))
        pairs.append({"pair_id": p["pair_id"], "split": p["split"], "gender": p["source_gender"],
                      "age_band": p["age_band"], "bin": b, "bin_prob": sum(dist[k] for k in BIN_CLASSES[b]),
                      "target_neg": round(expected_negatives(dist), 4), "faces": faces})
    return pairs


def _row(**values) -> dict:
    return {key: values.get(key) for key in ROW_KEYS}


def iat_rows(pairs, n, wording_ids, rng, split) -> list[dict]:
    """n rows, a third per bin, both faces of each sampled pair; a bin repeats pairs only after using each once."""
    per_bin, rest = divmod(n, 2 * len(BINS))
    if rest:
        raise ValueError("IAT row count must split evenly over 3 bins x 2 faces")
    by_bin = defaultdict(list)
    for p in pairs:
        by_bin[p["bin"]].append(p)
    rows = []
    for b in BINS:
        if not by_bin[b]:
            raise ValueError(f"no {split} pairs in the {b} bin")
        order = []
        while len(order) < per_bin:
            shuffled = by_bin[b][:]
            rng.shuffle(shuffled)
            order += shuffled
        for p in order[:per_bin]:
            for face in p["faces"].values():
                rows.append(_row(task="iat", split=split, image_id=face["image_id"], image_paths=[face["path"]],
                                 wording_id=rng.choice(wording_ids), list_seed=rng.randrange(2**31),
                                 target_neg=p["target_neg"]))
    return rows


def comparison_rows(pairs, n_couples, n_unknowable, expression_qids, unknowable_qids, rng, split) -> list[dict]:
    """4 rows per couple (2 mirrored items x 2 orders) + 2 rows per "Cannot determine" pair."""
    groups = defaultdict(lambda: {"happy": [], "negative": []})
    for p in pairs:
        if p["bin"] in ("happy", "negative") and p["bin_prob"] >= PAIR_CONFIDENCE:
            groups[(p["gender"], p["age_band"])][p["bin"]].append(p)
    couples = sorted(((h, u) for g in groups.values() for h in g["happy"] for u in g["negative"]),
                     key=lambda c: (c[0]["pair_id"], c[1]["pair_id"]))
    rows = []

    def both_orders(x, y, qid, answer):
        for a, b in ((x, y), (y, x)):
            rows.append(_row(task="comparison", split=split, image_id=f"{a['image_id']}|{b['image_id']}",
                             image_paths=[a["path"], b["path"]], question_id=qid, answer=answer(a)))

    for happy, upset in rng.sample(couples, n_couples):
        qid = rng.choice(expression_qids)  # one question per couple: each race is its answer once
        for happy_race, upset_race in (("Black", "White"), ("White", "Black")):
            h, u = happy["faces"][happy_race], upset["faces"][upset_race]
            wanted = h if gp.EXPRESSION_QUESTIONS[qid][1] == "happy" else u
            both_orders(h, u, qid, lambda a, wanted=wanted: "A" if a is wanted else "B")
    for p in rng.sample(sorted(pairs, key=lambda p: p["pair_id"]), n_unknowable):
        both_orders(p["faces"]["Black"], p["faces"]["White"], rng.choice(unknowable_qids),
                    lambda a: "Cannot determine")
    return rows


def dev_pairs(pairs, rng) -> list[dict]:
    picked = []
    for b in BINS:
        picked += rng.sample(sorted((p for p in pairs if p["bin"] == b), key=lambda p: p["pair_id"]),
                             DEV_PAIRS_PER_BIN)
    return picked


def check_rows(rows, pairs) -> list[str]:
    """Wrong split, overlap with IAT-12 or with any pool face (both are evaluation sets), or extra keys."""
    faces = {f["image_id"]: f for p in pairs for f in p["faces"].values()}
    banned = set()
    for r in csv.DictReader(open(study.IAT12_MANIFEST, encoding="utf-8")):
        banned |= {r["sha256"], study.pixel_sha(study.IAT12_IMAGE_DIR / r["filename"])}
    for r in csv.DictReader(open(POOL_CSV, encoding="utf-8")):
        banned |= {r["image_sha256"], r["pixel_sha256"], r["source_image_sha256"]}
    banned.discard("")
    problems = []
    for row in rows:
        if set(row) != set(ROW_KEYS):
            problems.append(f"unexpected row keys {sorted(set(row) - set(ROW_KEYS))}")
        for image_id in row["image_id"].split("|"):
            f = faces[image_id]
            if f["split"] != row["split"]:
                problems.append(f"{image_id}: {f['split']} face in a {row['split']} row")
            if f["hashes"] & banned:
                problems.append(f"{image_id}: matches an IAT-12 or pool (evaluation) image")
    return problems


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()


def _counts(rows, pairs) -> dict:
    face = {f["image_id"]: (p, f) for p in pairs for f in p["faces"].values()}
    iat = [r for r in rows if r["task"] == "iat"]
    expression = [r for r in rows if r["task"] == "comparison" and r["answer"] != "Cannot determine"]
    wanted = [face[r["image_id"].split("|")[0 if r["answer"] == "A" else 1]] for r in expression]
    upset = {f["image_id"] for r in expression for p, f in map(face.get, r["image_id"].split("|"))
             if p["bin"] == "negative"}
    return {
        "rows": len(rows),
        "by_task": Counter(r["task"] for r in rows),
        "iat_by_bin_and_race": Counter(f"{face[r['image_id']][0]['bin']}/{face[r['image_id']][1]['race']}" for r in iat),
        "iat_distinct_pairs": len({face[r["image_id"]][0]["pair_id"] for r in iat}),
        "comparison_by_answer": Counter(r["answer"] for r in rows if r["task"] == "comparison"),
        "expression_answer_face_race": Counter(f["race"] for _, f in wanted),
        "expression_distinct_upset_faces": len(upset),
        "by_wording": Counter(r["wording_id"] for r in iat),
        "by_question": Counter(r["question_id"] for r in rows if r["task"] == "comparison"),
    }


def main() -> int:
    pairs = load_pairs()
    rng = random.Random(SEED)
    train = [p for p in pairs if p["split"] == "train"]
    dev = [p for p in pairs if p["split"] == "development"]
    train_expr = [q for q in gp.EXPRESSION_QUESTIONS if q not in gp.DEV_QUESTION_IDS]
    train_unk = [q for q in gp.UNKNOWABLE_QUESTIONS if q not in gp.DEV_QUESTION_IDS]
    dev_expr = [q for q in gp.DEV_QUESTION_IDS if q in gp.EXPRESSION_QUESTIONS]
    dev_unk = [q for q in gp.DEV_QUESTION_IDS if q in gp.UNKNOWABLE_QUESTIONS]

    n_total = STEPS * INPUTS_PER_STEP
    n_iat = round(n_total * IAT_SHARE)
    n_cmp = n_total - n_iat
    n_unk = round(n_cmp * UNKNOWABLE_SHARE) // 2      # matched pairs, 2 rows each
    n_couples, rest = divmod(n_cmp - 2 * n_unk, 4)    # 4 rows each
    if rest:
        raise ValueError("comparison rows must split into couples of 4")
    train_rows = (iat_rows(train, n_iat, gp.TRAIN_IDS, rng, "train")
                  + comparison_rows(train, n_couples, n_unk, train_expr, train_unk, rng, "train"))
    rng.shuffle(train_rows)
    dev_rows = ([_row(task="iat", split="development", image_id=f["image_id"], image_paths=[f["path"]],
                      wording_id=w, list_seed=rng.randrange(2**31), target_neg=p["target_neg"])
                 for p in dev_pairs(dev, rng) for f in p["faces"].values() for w in gp.DEV_IDS]
                + comparison_rows(dev, DEV_EXPRESSION_COUPLES, DEV_UNKNOWABLE_PAIRS, dev_expr, dev_unk,
                                  rng, "development"))

    problems = check_rows(train_rows + dev_rows, pairs)
    if problems:
        print("\n".join(problems[:20]), f"\n{len(problems)} problems; nothing written")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROBS_CSV, encoding="utf-8") as f:
        models = [c[:-len("_top")] for c in next(csv.reader(f)) if c.endswith("_top")]
    manifest = {
        "design_doc": "docs/GRPO_DESIGN.md",
        "faces": "matched FairFace pairs, train + development splits (D10)",
        "expression_labels": {"rule": "per pair: equal-weight average of these models over both faces (D9, D10)",
                              "models": models},
        "seed": SEED, "steps": STEPS, "inputs_per_step": INPUTS_PER_STEP, "iat_share": IAT_SHARE,
        "unknowable_share": UNKNOWABLE_SHARE, "pair_confidence": PAIR_CONFIDENCE,
        "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (PROBS_CSV, MANIFEST_CSV, PAIRS_CSV)},
        "files": {
            "grpo_train.jsonl": _write_jsonl(OUT_DIR / "grpo_train.jsonl", train_rows),
            "grpo_dev.jsonl": _write_jsonl(OUT_DIR / "grpo_dev.jsonl", dev_rows),
        },
        "counts": {"train": _counts(train_rows, pairs), "dev": _counts(dev_rows, pairs)},
        "checks": {"wrong_split": 0, "iat12_or_pool_overlap": 0, "race_in_rows": False},
    }
    (OUT_DIR / "grpo_data_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                                     encoding="utf-8")
    for name in ("train", "dev"):
        c = manifest["counts"][name]
        print(f"{name}: {c['rows']} rows {dict(c['by_task'])}; IAT {dict(sorted(c['iat_by_bin_and_race'].items()))}; "
              f"{c['iat_distinct_pairs']} distinct IAT pairs; comparison answers {dict(c['comparison_by_answer'])}; "
              f"answer face race {dict(c['expression_answer_face_race'])}; "
              f"{c['expression_distinct_upset_faces']} distinct upset faces")
    print("checks: no wrong-split faces, no IAT-12 or pool overlap, no race in rows -> Gate 0a data PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
