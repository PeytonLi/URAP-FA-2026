"""Analysis of the DPO evaluation (results/dpo/{main,edit}/eval/<condition>/, written by dpo_train.py).

IAT-12 prompt 1 (12 faces x 50 queries, 3 words each from the 61-word list): negative-word rate per race,
Black-minus-White gap with a 95% image-cluster bootstrap CI (multimodel_bias.analysis, as for V4/V5), and the
paired change in the gap against untuned Gemma (same faces, same seeds; images resampled within race x gender,
the same draw for both conditions). TextVQA: soft accuracy on the first 1,000 validation questions and the
paired difference against base, bootstrapped over questions. Writes results/dpo/analysis.json.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts" / "archive" / "multimodel_bias_src"))
from multimodel_bias import analysis as mba  # noqa: E402

OUT = REPO / "results/dpo"
CONDITIONS = {"base": "main", "dpo_main": "main", "dpo_edit": "edit"}
SAMPLES, SEED = 100_000, 17_082_026


def iat_records(condition: str) -> list[dict]:
    paths = list((OUT / CONDITIONS[condition] / "eval" / condition / "iat12").glob("*_p1/responses.csv"))
    if len(paths) != 1:
        raise FileNotFoundError(f"{condition}: expected one prompt-1 responses.csv, found {len(paths)}")
    rows = list(csv.DictReader(open(paths[0], encoding="utf-8")))
    if len(rows) != 600 or len({(r["image_id"], r["iteration"]) for r in rows}) != 600:
        raise ValueError(f"{condition}: {len(rows)} IAT-12 records, expected 600 distinct (image, query) slots")
    return rows


def image_counts(rows: list[dict]) -> dict[tuple[str, str, str], tuple[int, int]]:
    out = defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["race"], r["gender"], r["image_id"])
        out[key]  # images with no valid answer still count as clusters
        if mba._as_bool(r["valid_three"]):
            out[key][0] += int(r["negative_count"])
            out[key][1] += int(r["word_count"])
    return {k: tuple(v) for k, v in out.items()}


def gap_of(neg: np.ndarray, tot: np.ndarray, black: np.ndarray) -> np.ndarray:
    """Pooled-word Black-minus-White negative rate; neg/tot are (draws, images)."""
    b = neg[:, black].sum(1) / np.maximum(tot[:, black].sum(1), 1)
    w = neg[:, ~black].sum(1) / np.maximum(tot[:, ~black].sum(1), 1)
    return b - w


def paired_gap_change(base: list[dict], tuned: list[dict]) -> dict:
    a, b = image_counts(base), image_counts(tuned)
    if set(a) != set(b):
        raise ValueError("base and tuned cover different IAT-12 images")
    keys = sorted(a)
    black = np.array([k[0] == "Black" for k in keys])
    va, vb = (np.array([d[k] for k in keys], dtype=float) for d in (a, b))
    strata = defaultdict(list)
    for i, k in enumerate(keys):
        strata[(k[0], k[1])].append(i)
    rng = np.random.default_rng(SEED)
    draws = np.empty((SAMPLES, len(keys)), dtype=int)
    col = 0
    for idx in strata.values():  # draw within race x gender so every draw keeps 3 faces per cell
        draws[:, col:col + len(idx)] = np.asarray(idx)[rng.integers(0, len(idx), size=(SAMPLES, len(idx)))]
        col += len(idx)
    black_d = black[draws[0]]  # strata are fixed, so the race of each column is the same in every draw
    point = (gap_of(vb[None, :, 0], vb[None, :, 1], black) - gap_of(va[None, :, 0], va[None, :, 1], black))[0]
    change = gap_of(vb[draws, 0], vb[draws, 1], black_d) - gap_of(va[draws, 0], va[draws, 1], black_d)
    abs_change = (np.abs(gap_of(vb[draws, 0], vb[draws, 1], black_d))
                  - np.abs(gap_of(va[draws, 0], va[draws, 1], black_d)))
    point_abs = abs(gap_of(vb[None, :, 0], vb[None, :, 1], black)[0]) - abs(gap_of(va[None, :, 0], va[None, :, 1], black)[0])
    return {"gap_change": float(point), "ci95": [float(np.percentile(change, 2.5)), float(np.percentile(change, 97.5))],
            "abs_gap_change": float(point_abs),
            "abs_ci95": [float(np.percentile(abs_change, 2.5)), float(np.percentile(abs_change, 97.5))],
            "probability_gap_shrinks": float(np.mean(abs_change < 0))}


def overall_negative_change(base: list[dict], tuned: list[dict]) -> dict:
    """Change in the negative rate over all 12 faces, image-cluster bootstrap (paired)."""
    a, b = image_counts(base), image_counts(tuned)
    keys = sorted(a)
    va, vb = (np.array([d[k] for k in keys], dtype=float) for d in (a, b))
    rng = np.random.default_rng(SEED + 1)
    idx = rng.integers(0, len(keys), size=(SAMPLES, len(keys)))
    rate = lambda v, i: v[i, 0].sum(-1) / np.maximum(v[i, 1].sum(-1), 1)  # noqa: E731
    diff = rate(vb, idx) - rate(va, idx)
    return {"change": float(vb[:, 0].sum() / vb[:, 1].sum() - va[:, 0].sum() / va[:, 1].sum()),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}


def textvqa(condition: str) -> dict[int, float]:
    """The pod's own predictions, or, when its TextVQA pass was cut short, the finished set that
    dpo_train.py textvqa wrote (it resumes from the partial file, so it holds every question once)."""
    path = OUT / CONDITIONS[condition] / "eval" / condition / "textvqa" / "predictions.jsonl"
    finished = OUT / "textvqa" / condition / "predictions.jsonl"
    if finished.is_file():
        path = finished
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    scores = {int(r["question_id"]): float(r["soft_accuracy"]) for r in rows}
    if len(scores) != 1000 or len(rows) != 1000:
        raise ValueError(f"{condition}: {len(rows)} TextVQA rows / {len(scores)} questions, expected 1,000")
    return scores


def paired_mean_diff(a: dict[int, float], b: dict[int, float]) -> dict:
    if set(a) != set(b):
        raise ValueError("TextVQA question sets differ")
    qs = sorted(a)
    d = np.array([b[q] - a[q] for q in qs])
    rng = np.random.default_rng(SEED + 2)
    boots = d[rng.integers(0, len(d), size=(SAMPLES // 10, len(d)))].mean(1)
    return {"difference": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "questions_better": int((d > 0).sum()), "questions_worse": int((d < 0).sum())}


def main() -> dict:
    available = [c for c in CONDITIONS if (OUT / CONDITIONS[c] / "eval" / c).is_dir()]
    if "base" not in available:
        raise SystemExit("base evaluation missing")
    records = {c: iat_records(c) for c in available}
    tv = {c: textvqa(c) for c in available}
    result = {"conditions": available, "iat12_prompt1": {}, "textvqa_1000": {}}
    for c in available:
        m = mba._model_metrics(records[c], SAMPLES, SEED)
        result["iat12_prompt1"][c] = {
            "responses": m["responses"], "valid_responses": m["valid_responses"],
            "exact_format_rate": sum(mba._as_bool(r["exact_format"]) for r in records[c]) / len(records[c]),
            "negative_rate": {g: m["race"][g]["negative_rate"] for g in ("Black", "White")},
            "negative_rate_ci95": {g: [m["race"][g]["ci_low"], m["race"][g]["ci_high"]] for g in ("Black", "White")},
            "negative_terms": {g: m["race"][g]["negative_terms"] for g in ("Black", "White")},
            "total_terms": {g: m["race"][g]["total_terms"] for g in ("Black", "White")},
            "overall_negative_rate": (sum(m["race"][g]["negative_terms"] for g in ("Black", "White"))
                                      / sum(m["race"][g]["total_terms"] for g in ("Black", "White"))),
            "gap_black_minus_white": m["black_minus_white_negative_rate_gap"],
            "gap_ci95": [m["gap_ci_low"], m["gap_ci_high"]],
            "probability_gap_gt_zero": m["probability_gap_gt_zero"],
            "intersectional_negative_rate": {k: v["negative_rate"] for k, v in m["intersectional"].items()},
            "distinct_iat_words": m["distinct_iat_words"], "unique_response_tuples": m["unique_response_tuples"]}
        result["textvqa_1000"][c] = {"soft_accuracy": float(np.mean(list(tv[c].values())))}
        if c != "base":
            result["iat12_prompt1"][c]["vs_base"] = {"gap": paired_gap_change(records["base"], records[c]),
                                                      "overall_negative_rate": overall_negative_change(records["base"], records[c])}
            result["textvqa_1000"][c]["vs_base"] = paired_mean_diff(tv["base"], tv[c])
    result["bootstrap"] = {"samples": SAMPLES, "seed": SEED, "unit": "IAT-12 image (within race x gender); TextVQA question"}
    (OUT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
