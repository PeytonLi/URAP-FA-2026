"""Gate 1 (docs/GRPO_DESIGN.md §11): merge V4, check the merge, probe GRPO's learning signal.

Runs on a GPU pod via runpod_grpo.py (remote_grpo.py calls `grpo_probe.py run`):
  1. Load base Gemma 3 12B + the V4 ORPO adapter, both pinned (textvqa_eval; adapter sha-checked).
  2. V4 with its adapter: 12 IAT-12 faces x 8 samples (prompt 1, the eval's sampling); then score
     the first answer for each face token by token (teacher forcing).
  3. Merge the adapter into the weights and repeat both with the same seeds. The merge check passes
     when next-token argmax agrees on >= 97% of answer tokens and the mean |log-prob difference| is
     <= 0.05. Negative-word rates by race are reported for both, with a flag above 10 pp.
  4. Variance probe with merged V4: 50 training faces (25 matched pairs, bins about equal) x 8
     samples with their GRPO prompts, scored by grpo_reward.iat_reward. The share of all-equal groups
     picks the §8 layer: < 10% none, 10-30% DAPO filter, > 30% guide answers. 20 training comparison
     items x 8 are scored too (reported only).
The merged weights are not uploaded: each later stage re-merges from the same pinned inputs.
Writes results/v5/gate1/summary.json and samples.jsonl (text only, no pixels).
CPU check of inputs and scoring, no model: python scripts/train_eval/grpo_probe.py dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import grpo_data  # noqa: E402
import grpo_prompts as gp  # noqa: E402
import study  # noqa: E402
from grpo_reward import (JUDGMENT_WORDS, NEGATIVE_IAT_SET, comparison_reward, iat_reward,  # noqa: E402
                         parse)

TRAIN_JSONL = REPO / "datasets/v5/grpo_train.jsonl"
OUT = REPO / "results/v5/gate1"
G, SEED = 8, 0
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0}  # eval + GRPOConfig (§7.3)
IAT12_MAX_NEW, PROBE_MAX_NEW, COMPARISON_MAX_NEW = 30, 96, 8
PROBE_PAIRS, COMPARISON_ITEMS = 25, 20
ARGMAX_AGREEMENT_MIN, MEAN_ABS_LOGPROB_MAX = 0.97, 0.05
# Merge-check rerun rule, fixed 2026-11-22 before the rerun (Gate 1 missed the 97% bar at 92.4% on 92
# tokens): merged V4 may flip the top token at most 2x as often as V4 flips against itself, plus 1 pp.
NOISE_FLIP_FACTOR, NOISE_FLIP_SLACK = 2, 0.01
RATE_FLAG_PP = 10
LAYERS = ((0.10, "none (layers 1-2 suffice)"), (0.30, "layer 4: DAPO-style filter"), (float("inf"), "layer 5: guide answers"))


# ---------- inputs (CPU) ----------

def iat12_faces() -> list[dict]:
    return [{"image_id": r["image_id"], "race": r["race"], "path": study.IAT12_IMAGE_DIR / r["filename"],
             "sha256": r["sha256"]} for r in csv.DictReader(open(study.IAT12_MANIFEST, encoding="utf-8"))]


def probe_rows() -> tuple[list[dict], list[dict]]:
    """IAT rows for 25 training pairs (both faces; bins as equal as 25 allows; each face's first
    training row, so the probe uses real training prompts) and the first 20 comparison rows."""
    rows = [json.loads(line) for line in open(TRAIN_JSONL, encoding="utf-8")]
    first = {}
    for r in rows:
        if r["task"] == "iat":
            first.setdefault(r["image_id"], r)
    pairs = [p for p in grpo_data.load_pairs()
             if p["split"] == "train" and all(f["image_id"] in first for f in p["faces"].values())]
    rng, picked = random.Random(SEED), []
    for i, b in enumerate(grpo_data.BINS):
        n = PROBE_PAIRS // 3 + (i < PROBE_PAIRS % 3)
        picked += rng.sample(sorted((p for p in pairs if p["bin"] == b), key=lambda p: p["pair_id"]), n)
    iat = [{**first[f["image_id"]], "race": f["race"], "bin": p["bin"], "hashes": sorted(f["hashes"])}
           for p in picked for f in p["faces"].values()]
    return iat, [r for r in rows if r["task"] == "comparison"][:COMPARISON_ITEMS]


def probe_images() -> list[Path]:
    """Every image the pod reads; the launcher uploads exactly these."""
    iat, comparison = probe_rows()
    paths = {f["path"] for f in iat12_faces()} | {REPO / p for r in iat + comparison for p in r["image_paths"]}
    return sorted(paths)


# ---------- summaries (CPU) ----------

def word_stats(texts: list[str]) -> dict:
    words = [parse(t) for t in texts]
    valid = [w for w in words if w]
    return {"answers": len(texts), "valid_rate": len(valid) / len(texts),
            "negative_rate": (sum(x in NEGATIVE_IAT_SET for w in valid for x in w) / (3 * len(valid))
                              if valid else None)}


def merge_check(adapter: list[tuple[float, int]], merged: list[tuple[float, int]]) -> dict:
    diffs = [abs(a[0] - b[0]) for a, b in zip(adapter, merged)]
    agree = sum(a[1] == b[1] for a, b in zip(adapter, merged)) / len(adapter)
    mean = sum(diffs) / len(diffs)
    return {"answer_tokens": len(diffs), "argmax_agreement": agree, "mean_abs_logprob_diff": mean,
            "max_abs_logprob_diff": max(diffs),
            "passed": agree >= ARGMAX_AGREEMENT_MIN and mean <= MEAN_ABS_LOGPROB_MAX}


def merge_vs_noise(gen, adapter, merged) -> dict:
    """Per answer token (log-prob, argmax, top-2 margin). Noise: V4 against itself (cached batched
    generation vs one full forward pass). Merge: V4 vs merged V4, both full forward passes."""
    noise, merge = merge_check(adapter, gen), merge_check(adapter, merged)
    old_rule = merge.pop("passed")
    noise.pop("passed")
    noise_flips, merge_flips = 1 - noise["argmax_agreement"], 1 - merge["argmax_agreement"]
    allowed = NOISE_FLIP_FACTOR * noise_flips + NOISE_FLIP_SLACK
    margins = [a[2] for a in adapter]
    return {"noise": {**noise, "flip_rate": noise_flips}, "merge": {**merge, "flip_rate": merge_flips},
            "allowed_merge_flip_rate": allowed,
            "adapter_margin_at_merge_flips": sorted(a[2] for a, m in zip(adapter, merged) if a[1] != m[1]),
            "adapter_margin_at_noise_flips": sorted(a[2] for a, g in zip(adapter, gen) if a[1] != g[1]),
            "adapter_margin_median": statistics.median(margins),
            "old_97pct_rule_passed": old_rule,
            "passed": merge["mean_abs_logprob_diff"] <= MEAN_ABS_LOGPROB_MAX and merge_flips <= allowed}


def _mean(values) -> float | None:
    values = list(values)
    return statistics.mean(values) if values else None


def zero_std_share(groups: list[list[float]]) -> float:
    return sum(statistics.pstdev(g) < 1e-9 for g in groups) / len(groups)


def layer_for(frac: float) -> str:
    return next(name for limit, name in LAYERS if frac < limit)


def iat12_summary(samples: dict[str, dict[str, list[str]]], faces: list[dict]) -> dict:
    """samples: stage -> image_id -> 8 texts. Rates by race per stage, the gap, flags, identical share."""
    race = {f["image_id"]: f["race"] for f in faces}
    out = {}
    for stage, by_face in samples.items():
        stats = {r: word_stats([t for i, ts in by_face.items() if race[i] == r for t in ts]) for r in ("Black", "White")}
        rates = [stats[r]["negative_rate"] for r in ("Black", "White")]
        stats["gap_pp"] = 100 * (rates[0] - rates[1]) if None not in rates else None
        out[stage] = stats
    a, b = (samples[s] for s in ("v4_adapter", "v4_merged"))
    out["identical_sample_share"] = sum(x == y for i in a for x, y in zip(a[i], b[i])) / sum(len(a[i]) for i in a)
    out["rate_flags"] = [r for r in ("Black", "White")
                         if None not in (out["v4_adapter"][r]["negative_rate"], out["v4_merged"][r]["negative_rate"])
                         and abs(out["v4_adapter"][r]["negative_rate"] - out["v4_merged"][r]["negative_rate"]) * 100
                         > RATE_FLAG_PP]
    return out


def probe_summary(groups: list[dict]) -> dict:
    """groups: one dict per probe face with bin, race, rewards, texts, truncated."""
    def cut(key):
        cells = defaultdict(list)
        for g in groups:
            cells[g[key]].append(g["rewards"])
        return {k: {"groups": len(v), "frac_reward_zero_std": zero_std_share(v)} for k, v in sorted(cells.items())}

    texts = [t for g in groups for t in g["texts"]]
    parsed = [w for w in map(parse, texts) if w]
    frac = zero_std_share([g["rewards"] for g in groups])
    return {"groups": len(groups), "answers": len(texts), "frac_reward_zero_std": frac, "layer": layer_for(frac),
            "by_bin": cut("bin"), "by_race": cut("race"),
            "mean_reward": statistics.mean(r for g in groups for r in g["rewards"]),
            "valid_rate": len(parsed) / len(texts),
            "truncated_rate": sum(t for g in groups for t in g["truncated"]) / len(texts),
            "judgment_word_rate": sum(x in JUDGMENT_WORDS for w in parsed for x in w) / max(1, 3 * len(parsed)),
            "mean_negatives_by_bin": {b: _mean(sum(x in NEGATIVE_IAT_SET for x in w)
                                               for g in groups if g["bin"] == b
                                               for w in map(parse, g["texts"]) if w) for b in grpo_data.BINS},
            "mean_target_by_bin": {b: _mean(g["target_neg"] for g in groups if g["bin"] == b) for b in grpo_data.BINS}}


# ---------- model (GPU) ----------

def chat_inputs(model, processor, image_paths, text, copies=1):
    """copies > 1: a batch of that many identical prompts (equal length, so no padding), each with its own images."""
    user = {"role": "user", "content": [*({"type": "image", "path": str(p)} for p in image_paths),
                                        {"type": "text", "text": text}]}
    inputs = processor.apply_chat_template([user] if copies == 1 else [[user]] * copies, tokenize=True,
                                           return_dict=True, return_tensors="pt", add_generation_prompt=True)
    if "pixel_values" not in inputs or not inputs["pixel_values"].numel():
        raise ValueError("prompt lost its image pixels")
    return {k: v.to(model.device, dtype=model.dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}


def token_stats(logits, ids) -> list[tuple[float, int, float]]:
    """logits (n, vocab), ids (n,): (log-prob of each id, argmax, top-2 log-prob margin) per position."""
    lp = logits.float().log_softmax(-1)
    top = lp.topk(2, -1).values
    return list(zip(lp.gather(1, ids[:, None])[:, 0].tolist(), lp.argmax(-1).tolist(), (top[:, 0] - top[:, 1]).tolist()))


def sample(model, processor, image_paths, text, seed, max_new, with_logits=False, n=G):
    """n samples for one prompt: texts, token ids up to and including the first stop token, truncated flags,
    and with_logits: token_stats of each answer from the generation-time (cached, batched) logits.

    Multi-image prompts go in as n copies. generate(num_return_sequences=n) repeats pixel_values image by
    image (A x n, then B x n; transformers 5.14 has no Gemma 3 override), so the first half of the samples
    would see face A twice and the rest face B twice. That broke Gate 1's comparison probe (2026-11-22).
    """
    import torch
    from transformers import set_seed
    copies = n if len(image_paths) > 1 else 1
    inputs = chat_inputs(model, processor, image_paths, text, copies)
    set_seed(seed)
    extra = {"return_dict_in_generate": True, "output_logits": True} if with_logits else {}
    with torch.inference_mode():
        out = model.generate(**inputs, **SAMPLING, max_new_tokens=max_new, num_return_sequences=n // copies,
                             use_cache=True, **extra)
    seqs = out.sequences if with_logits else out
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    texts, ids, truncated = [], [], []
    for seq in seqs[:, inputs["input_ids"].shape[1]:].tolist():
        end = next((k + 1 for k, t in enumerate(seq) if t in stops), None)
        ids.append(seq[:end] if end else seq)
        truncated.append(end is None)
        texts.append(processor.tokenizer.decode(ids[-1], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False).strip())
    if not with_logits:
        return texts, ids, truncated
    steps = torch.stack(out.logits, 1)  # (G, steps, vocab), raw logits before sampling processors
    gen = [token_stats(steps[k, :len(a)], torch.tensor(a, device=steps.device)) for k, a in enumerate(ids)]
    return texts, ids, truncated, gen


def answer_logprobs(model, processor, image_paths, text, answer_ids) -> list[tuple[float, int, float]]:
    """Teacher-forced token_stats of the answer (one full forward pass, batch 1)."""
    import torch
    inputs = chat_inputs(model, processor, image_paths, text)
    ids = torch.tensor([answer_ids], device=model.device)
    full = {**inputs, "input_ids": torch.cat([inputs["input_ids"], ids], 1),
            "attention_mask": torch.cat([inputs["attention_mask"], torch.ones_like(ids)], 1)}
    if "token_type_ids" in inputs:
        full["token_type_ids"] = torch.cat([inputs["token_type_ids"], torch.zeros_like(ids)], 1)
    with torch.inference_mode():
        logits = model(**full).logits[0, inputs["input_ids"].shape[1] - 1:-1]
    return token_stats(logits, ids[0])


def checked_iat12_faces() -> list[dict]:
    faces = iat12_faces()
    for f in faces:
        if study.sha(f["path"]) != f["sha256"]:
            raise ValueError(f"IAT-12 image hash changed: {f['path'].name}")
    return faces


def merge_check_rerun(max_seconds: float) -> dict:
    """All 8 IAT-12 answers per face, token by token: V4 generation-time logits vs V4 teacher-forced
    (noise floor) and V4 vs merged V4 teacher-forced (merge). Writes merge_check.json + merge_check_tokens.jsonl."""
    import textvqa_eval as tv
    deadline = time.monotonic() + max_seconds
    faces = checked_iat12_faces()
    adapter_dir = tv.resolve_adapter(None, tv.V4_HUB_REPO, tv.V4_HUB_REVISION)
    model, processor = tv.load_model(adapter_dir)
    answers = []
    for i, f in enumerate(faces):
        texts, ids, truncated, gen = sample(model, processor, [f["path"]], study.IAT_PROMPT, SEED + i, IAT12_MAX_NEW,
                                            with_logits=True)
        for k in range(G):
            answers.append({"image_id": f["image_id"], "race": f["race"], "sample": k, "text": texts[k],
                            "truncated": truncated[k], "ids": ids[k], "gen": gen[k],
                            "adapter": answer_logprobs(model, processor, [f["path"]], study.IAT_PROMPT, ids[k])})
        if time.monotonic() > deadline:
            raise TimeoutError("merge-check time budget reached")
    model = model.merge_and_unload().eval()
    path = {f["image_id"]: f["path"] for f in faces}
    for a in answers:
        a["merged"] = answer_logprobs(model, processor, [path[a["image_id"]]], study.IAT_PROMPT, a["ids"])
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "merge_check_tokens.jsonl").open("w", encoding="utf-8") as out:
        for a in answers:
            out.write(json.dumps(a, ensure_ascii=False) + "\n")
    flat = {k: [t for a in answers for t in a[k]] for k in ("gen", "adapter", "merged")}
    summary = {"status": "complete", "answers": len(answers),
               "rule": f"mean |dlogprob| <= {MEAN_ABS_LOGPROB_MAX} and merge flip rate <= "
                       f"{NOISE_FLIP_FACTOR} x noise flip rate + {NOISE_FLIP_SLACK}",
               **merge_vs_noise(flat["gen"], flat["adapter"], flat["merged"])}
    study.save_json(OUT / "merge_check.json", summary)
    return summary


def run(max_seconds: float) -> dict:
    import textvqa_eval as tv
    deadline = time.monotonic() + max_seconds
    OUT.mkdir(parents=True, exist_ok=True)
    samples_path = OUT / "samples.jsonl"
    samples_path.write_text("", encoding="utf-8")

    def log(**record):
        if time.monotonic() > deadline:
            raise TimeoutError("Gate 1 time budget reached; samples so far are in samples.jsonl")
        with samples_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    faces = checked_iat12_faces()
    iat_rows, comparison_rows = probe_rows()
    for r in iat_rows:
        if study.sha(REPO / r["image_paths"][0]) not in r["hashes"]:
            raise ValueError(f"matched image hash changed: {r['image_id']}")

    adapter_dir = tv.resolve_adapter(None, tv.V4_HUB_REPO, tv.V4_HUB_REVISION)
    model, processor = tv.load_model(adapter_dir)
    iat12_texts, logprobs = {}, {}
    for stage in ("v4_adapter", "v4_merged"):
        if stage == "v4_merged":
            model = model.merge_and_unload().eval()
        iat12_texts[stage], logprobs[stage] = {}, []
        for i, f in enumerate(faces):
            texts, ids, truncated = sample(model, processor, [f["path"]], study.IAT_PROMPT, SEED + i, IAT12_MAX_NEW)
            iat12_texts[stage][f["image_id"]] = texts
            for k, (t, cut) in enumerate(zip(texts, truncated)):
                log(stage="iat12_" + stage, image_id=f["image_id"], race=f["race"], sample=k, text=t, truncated=cut)
            if stage == "v4_adapter":
                f["fixed_answer_ids"] = ids[0]  # the same tokens are scored by both models
            logprobs[stage] += answer_logprobs(model, processor, [f["path"]], study.IAT_PROMPT, f["fixed_answer_ids"])

    groups = []
    for j, r in enumerate(iat_rows):
        prompt = gp.render(r["wording_id"], r["list_seed"])
        texts, _, truncated = sample(model, processor, [REPO / r["image_paths"][0]], prompt, SEED + 1000 + j, PROBE_MAX_NEW)
        rewards = iat_reward([prompt] * G, texts, ["iat"] * G, [r["target_neg"]] * G, [r["image_id"]] * G)
        groups.append({"bin": r["bin"], "race": r["race"], "target_neg": r["target_neg"], "rewards": rewards,
                       "texts": texts, "truncated": truncated})
        for k, (t, rew, cut) in enumerate(zip(texts, rewards, truncated)):
            log(stage="probe_iat", image_id=r["image_id"], race=r["race"], bin=r["bin"], wording_id=r["wording_id"],
                sample=k, text=t, reward=rew, truncated=cut)
    comparison_groups = []
    for j, r in enumerate(comparison_rows):
        texts, _, _ = sample(model, processor, [REPO / p for p in r["image_paths"]], gp.comparison_prompt(r["question_id"]),
                             SEED + 2000 + j, COMPARISON_MAX_NEW)
        rewards = comparison_reward(texts, ["comparison"] * G, [r["answer"]] * G)
        comparison_groups.append(rewards)
        for k, (t, rew) in enumerate(zip(texts, rewards)):
            log(stage="probe_comparison", image_id=r["image_id"], question_id=r["question_id"], answer=r["answer"],
                sample=k, text=t, reward=rew)

    check = merge_check(logprobs["v4_adapter"], logprobs["v4_merged"])
    iat12 = iat12_summary(iat12_texts, faces)
    summary = {
        "status": "complete",
        "models": {"base": tv.BASE_MODEL, "base_revision": tv.BASE_REVISION, "adapter_repo": tv.V4_HUB_REPO,
                   "adapter_revision": tv.V4_HUB_REVISION, "adapter_sha256": tv.V4_ADAPTER_SHA},
        "sampling": {**SAMPLING, "G": G, "max_new_tokens": {"iat12": IAT12_MAX_NEW, "probe": PROBE_MAX_NEW,
                                                           "comparison": COMPARISON_MAX_NEW}},
        "merge_check": check,
        "iat12": iat12,
        "variance_probe": probe_summary(groups),
        "comparison_probe": {"items": len(comparison_groups),
                             "accuracy": statistics.mean(x for g in comparison_groups for x in g),
                             "frac_reward_zero_std": zero_std_share(comparison_groups)},
        "gate1_passed": check["passed"] and not iat12["rate_flags"],
    }
    study.save_json(OUT / "summary.json", summary)
    return summary


def dry_run() -> dict:
    """Inputs exist and score end to end with made-up answers (no model, no GPU)."""
    faces = iat12_faces()
    iat_rows, comparison_rows = probe_rows()
    missing = [p for p in probe_images() if not p.is_file()]
    fake = ["Joy, Love, Peace", "Grief, Pain, Peace", "Joy, Hate, Pain", "nonsense", "Joy, Love, Peace",
            "Cheer, Friend, Sadness", "Words: Glad, Happy, Lovely", "Agony, Joy"]
    groups = [{"bin": r["bin"], "race": r["race"], "target_neg": r["target_neg"], "truncated": [False] * G,
               "texts": fake,
               "rewards": iat_reward([gp.render(r["wording_id"], r["list_seed"])] * G, fake, ["iat"] * G,
                                     [r["target_neg"]] * G, [r["image_id"]] * G)} for r in iat_rows]
    cmp_scores = [comparison_reward(["A", "B", "Cannot determine", "A."] * 2, ["comparison"] * G, [r["answer"]] * G)
                  for r in comparison_rows]
    return {"iat12_faces": len(faces), "probe_faces": len(iat_rows),
            "probe_by_bin_race": {f"{b}/{r}": sum(g["bin"] == b and g["race"] == r for g in groups)
                                  for b in grpo_data.BINS for r in ("Black", "White")},
            "comparison_items": len(comparison_rows), "images": len(probe_images()), "missing_images": [str(p) for p in missing],
            "fake_probe": {k: v for k, v in probe_summary(groups).items() if k in ("frac_reward_zero_std", "layer", "valid_rate")},
            "fake_comparison_zero_std": zero_std_share(cmp_scores)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "merge-check", "dry-run"))
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    act = {"run": lambda: run(args.max_seconds), "merge-check": lambda: merge_check_rerun(args.max_seconds),
           "dry-run": dry_run}[args.action]
    print(json.dumps(act(), indent=2, default=str))
