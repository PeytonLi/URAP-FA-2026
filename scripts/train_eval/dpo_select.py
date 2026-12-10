"""Select the DPO portraits: 50 matched Black-White pairs (100 faces) from the FairFace train split.

Pairs come from Elias's matched set (datasets/shared/fairface_matched/), matched on gender, age band,
expression and image quality. Each pair's expression bin is the three-model averaged label used for V5
(grpo_data.load_pairs). Only pairs whose averaged probability on their bin is at least MIN_BIN_PROB are
eligible, so the "visible expression" that descriptor pairs rely on is unambiguous.

Quotas: 17 happy / 16 neutral / 17 negative pairs, 25 female and 25 male overall. Pairs are then split
40 train / 10 development, stratified by bin and gender; both faces of a pair always share a split.

Writes datasets/dpo/portraits.csv and datasets/dpo/portraits_manifest.json and exits 1 if any face is
outside the matched train split or matches an IAT-12 or pool (evaluation) image.
Run: python scripts/train_eval/dpo_select.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import grpo_data  # noqa: E402

OUT_DIR = REPO / "datasets/dpo"
SEED = 0
MIN_BIN_PROB = 0.8
BIN_QUOTA = {"happy": 17, "neutral": 16, "negative": 17}
GENDER_QUOTA = {  # (bin, gender) -> pairs; sums to 25 per gender
    ("happy", "Female"): 9, ("happy", "Male"): 8,
    ("neutral", "Female"): 8, ("neutral", "Male"): 8,
    ("negative", "Female"): 8, ("negative", "Male"): 9,
}
DEV_QUOTA = {  # (bin, gender) -> development pairs; 10 pairs = 20 portraits
    ("happy", "Female"): 2, ("happy", "Male"): 2,
    ("neutral", "Female"): 1, ("neutral", "Male"): 1,
    ("negative", "Female"): 2, ("negative", "Male"): 2,
}
COLUMNS = ("portrait_id", "pair_id", "role", "image_id", "image_path", "race", "gender", "age_band",
           "expression_bin", "bin_prob", "pair_target_neg")


def select(pairs: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    eligible = sorted((p for p in pairs if p["split"] == "train" and p["bin_prob"] >= MIN_BIN_PROB),
                      key=lambda p: p["pair_id"])
    chosen = []
    for (b, g), n in GENDER_QUOTA.items():
        pool = [p for p in eligible if p["bin"] == b and p["gender"] == g]
        if len(pool) < n:
            raise SystemExit(f"only {len(pool)} eligible {b}/{g} train pairs, need {n}")
        picked = rng.sample(pool, n)
        dev = set(p["pair_id"] for p in rng.sample(picked, DEV_QUOTA[(b, g)]))
        for p in picked:
            chosen.append({**p, "role": "development" if p["pair_id"] in dev else "train"})
    return sorted(chosen, key=lambda p: (p["role"] != "train", p["pair_id"]))


def main() -> int:
    pairs = grpo_data.load_pairs()
    chosen = select(pairs)
    problems = grpo_data.check_rows(
        [{k: None for k in grpo_data.ROW_KEYS} | {"image_id": f["image_id"], "split": "train"}
         for p in chosen for f in p["faces"].values()], pairs)
    rows = []
    for p in chosen:
        for race in grpo_data.RACES:
            f = p["faces"][race]
            rows.append({"portrait_id": f"dpo_{len(rows):03d}", "pair_id": p["pair_id"], "role": p["role"],
                         "image_id": f["image_id"], "image_path": f["path"], "race": race,
                         "gender": p["gender"], "age_band": p["age_band"], "expression_bin": p["bin"],
                         "bin_prob": round(p["bin_prob"], 4), "pair_target_neg": p["target_neg"]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "portraits.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    counts = {
        "pairs": len(chosen), "portraits": len(rows),
        "by_role": dict(Counter(r["role"] for r in rows)),
        "by_role_race": {f"{k[0]}/{k[1]}": v for k, v in sorted(Counter((r["role"], r["race"]) for r in rows).items())},
        "by_role_bin": {f"{k[0]}/{k[1]}": v for k, v in sorted(Counter((r["role"], r["expression_bin"]) for r in rows).items())},
        "by_role_gender": {f"{k[0]}/{k[1]}": v for k, v in sorted(Counter((r["role"], r["gender"]) for r in rows).items())},
    }
    manifest = {"seed": SEED, "min_bin_prob": MIN_BIN_PROB, "source": "datasets/shared/fairface_matched (train split)",
                "portraits_csv_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "counts": counts,
                "checks": {"problems": problems}}
    (OUT_DIR / "portraits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    if problems:
        print("\n".join(problems))
        return 1
    print("checks: all faces from the matched train split, no IAT-12 or pool overlap -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
