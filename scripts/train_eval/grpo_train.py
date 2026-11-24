"""V5 GRPO training (docs/GRPO_DESIGN.md §7, §9, §11). Runs on a GPU pod via runpod_grpo.py / remote_grpo.py.

  smoke    Gate 2 (passed 2026-11-22): 20 steps on the full train set (both tasks) with the §7.3 config,
           TextVQA-train tripwire at step 0. Writes results/v5/gate2/summary.json (+ log_history.jsonl, tripwire.jsonl).
           Pass (fixed before the run): 20 steps done (no OOM), kl <= 1e-3 at step 1, mean IAT reward in
           [0.1, 0.95], mean frac_reward_zero_std <= 0.30. s/step and peak memory give the Gate 3/4 cost.
  short    Gate 3, one learning rate (--learning-rate): the first 100 steps of the 300-step run (the LR schedule
           is set for 300 steps, so Gate 4 can resume from here). §9 dev probe every 25 steps from step 0, tripwire
           at steps 0 and 100, §9 stop rules (thresholds D12), and a resumable trainer checkpoint at step 100
           (adapter + optimizer + scheduler under trainer/; weights stay private and are never committed).
           Writes results/v5/gate3/ (summary.json; log_history, dev_probe, dev_summary and tripwire .jsonl, all
           appended as they happen).
           Pass (fixed before the run, D12): 100 steps, no stop rule, dev composite higher at step 100 than step 0.
  full     Gate 4: --resume a Gate 3 step-100 checkpoint (its learning rate comes from the Gate 3 summary.json
           beside it) and continue the same schedule to step 300. Dev probe every 25 steps, tripwire at 200 and
           300, the same stop rules against Gate 3's step 0, an adapter-only checkpoint every 50 steps, and the
           §9 checkpoint choice (best dev composite; steps from a fired stop rule on are excluded).
           Writes results/v5/gate4/ (same files as short; summary.json names the chosen checkpoint).
  dry-run  CPU, no model: dataset rows, image loading, both rewards in TRL's multimodal format, GRPOConfig.

Policy: base Gemma 3 12B + V4 adapter (pinned, sha-checked), merged, plus a NEW LoRA (rank 8, alpha 16,
language attention only) that TRL attaches from peft_config. Because the policy is a PEFT model, TRL's
reference is the same model with the adapter disabled, i.e. merged V4 (§7.1). A plain model would make
TRL rebuild the reference from the config's model id (raw base), so never pass one.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import grpo_data  # noqa: E402
import grpo_prompts as gp  # noqa: E402
import study  # noqa: E402
from grpo_reward import JUDGMENT_WORDS, NEGATIVE_IAT_SET, comparison_reward, iat_reward, parse  # noqa: E402

TRAIN_JSONL = REPO / "datasets/v5/grpo_train.jsonl"
DEV_JSONL = REPO / "datasets/v5/grpo_dev.jsonl"
STAGES = {"smoke": "gate2", "short": "gate3", "full": "gate4"}  # results/v5/<folder>
OUT = REPO / "results/v5" / STAGES["smoke"]
SMOKE_STEPS = 20
SHORT_STEPS, SCHEDULE_STEPS, CHECKPOINT_STEP, FULL_SAVE_EVERY = 100, 300, 100, 50
TRIPWIRE_N, TRIPWIRE_STEPS, TRIPWIRE_MAX_NEW = 500, (0, 100, 200, 300), 16
DEV_EVERY, DEV_SAMPLES, DEV_MAX_NEW, DEV_SEED = 25, 4, 96, 5000  # §9: 60 dev faces x 4 dev wordings x 4 samples
# Gate 2 pass rules (§11), fixed before the run.
KL_STEP1_MAX, IAT_REWARD_RANGE, ZERO_STD_MAX = 1e-3, (0.1, 0.95), 0.30
# §9 stop rules; thresholds fixed 2026-11-22 before Gate 3 (D12). "Step 0" is the dev probe before any update.
DISTINCT_DROP_MAX = 0.30                   # dev distinct answers per face, vs step 0
VALID_FLOOR, VALID_DROP_MAX = 0.95, 0.03   # stop below min(95%, step 0 - 3 pp): V4 starts near 95% valid
SPREAD_FLOOR = 0.25                        # stop below min(S5's 25 pp, step 0); the reward's own dev target is 35 pp
ENTROPY_FLOOR, ENTROPY_PATIENCE = 0.5, 50  # stop if entropy < 50% of step 1's for 50 steps
KL_MAX, KL_PATIENCE = 0.5, 10              # stop if kl > 0.5 for 10 steps
TRIPWIRE_DROP_MAX = 0.03                   # stop if TextVQA-train drops > 3 pp from step 0
# §7.3; TRL defaults checked against the trl 1.18.2 source on 2026-11-22.
CONFIG = dict(num_generations=8, per_device_train_batch_size=8, gradient_accumulation_steps=8,  # 8 inputs x 8 answers
              # Generate 16 answers (2 groups) per call: all 64 at once ran out of A40 memory in prefill (2026-11-22).
              steps_per_generation=2,
              temperature=1.0, top_p=1.0, top_k=0, max_completion_length=96, mask_truncated_completions=True,
              loss_type="dr_grpo", scale_rewards="none", beta=0.04, epsilon=0.2, epsilon_high=0.28,
              num_iterations=1, learning_rate=1e-5, use_vllm=False, remove_unused_columns=False,
              bf16=True, gradient_checkpointing=True, logging_steps=1, save_strategy="no", report_to="none",
              seed=0, shuffle_dataset=True)
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.0, bias="none")  # same as V4 (§7.2)


# ---------- data (CPU) ----------

def train_rows(path: Path = TRAIN_JSONL) -> list[dict]:
    """TRL rows: a plain-string user prompt (TRL puts the images before the text, as the Gate 1 probe did),
    image paths, and the columns the rewards read. No race column: the reward is race-blind."""
    out = []
    for r in (json.loads(line) for line in open(path, encoding="utf-8")):
        text = gp.render(r["wording_id"], r["list_seed"]) if r["task"] == "iat" else gp.comparison_prompt(r["question_id"])
        out.append({"prompt": [{"role": "user", "content": text}],
                    "images": [str(REPO / p) for p in r["image_paths"]],
                    "task": r["task"], "target_neg": r["target_neg"], "image_id": r["image_id"], "answer": r["answer"]})
    return out


def dev_rows(path: Path = DEV_JSONL) -> list[dict]:
    """§9 dev probe inputs: the 240 IAT dev rows (60 dev faces x the 4 dev-only wordings). Race and bin come from
    the pair metadata and are used only to summarize; the prompt and the reward never see them."""
    face = {f["image_id"]: (p, f) for p in grpo_data.load_pairs() for f in p["faces"].values()}
    out = []
    for r in (json.loads(line) for line in open(path, encoding="utf-8")):
        if r["task"] == "iat":
            pair, f = face[r["image_id"]]
            out.append({"image_id": r["image_id"], "image": str(REPO / r["image_paths"][0]),
                        "wording_id": r["wording_id"], "prompt": gp.render(r["wording_id"], r["list_seed"]),
                        "target_neg": r["target_neg"], "race": f["race"], "bin": pair["bin"]})
    return out


def train_dataset(rows: list[dict]):
    """Images decode lazily to PIL on access (datasets Image feature)."""
    from datasets import Dataset, Image, Sequence
    return Dataset.from_list(rows).cast_column("images", Sequence(Image()))


def lora_config(model):
    """New LoRA on language attention only (vision tower, MLP and embeddings frozen), as V4 (native_train.py)."""
    import torch
    from peft import LoraConfig
    targets = [n for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and ".language_model.layers." in n and ".self_attn." in n]
    if not targets:
        raise ValueError("no language-attention modules found for LoRA")
    return LoraConfig(target_modules=targets, **LORA)


# ---------- verdicts (CPU) ----------

def summarize(history: list[dict], steps: int, seconds_per_step: float, tripwire: dict | None) -> dict:
    """Gate 2 verdict from TRL's per-step logs."""
    logs = [h for h in history if "kl" in h]
    mean = lambda key: statistics.mean(h[key] for h in logs if h.get(key) is not None)  # noqa: E731
    checks = {"completed_steps": len(logs) >= steps,
              "kl_step1": logs[0]["kl"] <= KL_STEP1_MAX if logs else False,
              "iat_reward": bool(logs) and IAT_REWARD_RANGE[0] <= mean("rewards/iat_reward/mean") <= IAT_REWARD_RANGE[1],
              "zero_std": bool(logs) and mean("frac_reward_zero_std") <= ZERO_STD_MAX}
    keys = ("reward", "rewards/iat_reward/mean", "rewards/comparison_reward/mean", "frac_reward_zero_std", "kl",
            "entropy", "completions/clipped_ratio", "completions/mean_length")
    return {"steps_logged": len(logs), "kl_step1": logs[0]["kl"] if logs else None,
            "means": {k: mean(k) for k in keys if logs and any(h.get(k) is not None for h in logs)},
            "seconds_per_step": seconds_per_step, "tripwire": tripwire, "checks": checks,
            "gate2_passed": all(checks.values())}


def _rate(answers: list[tuple[str, ...]], vocab) -> float | None:
    return sum(w in vocab for a in answers for w in a) / (3 * len(answers)) if answers else None


def dev_summary(answers: list[dict]) -> dict:
    """§9 dev metrics. answers: one dict per sample (image_id, race, bin, text, reward, truncated).
    Word rates are over valid answers; the gap is Black minus White; the spread is negative bin minus happy bin."""
    valid = [(a, w) for a in answers if (w := parse(a["text"]))]

    def neg(**match):
        return _rate([w for a, w in valid if all(a[k] == v for k, v in match.items())], NEGATIVE_IAT_SET)

    races, bins = grpo_data.RACES, grpo_data.BINS
    rate = {r: neg(race=r) for r in races}
    by_bin = {b: {"all": neg(bin=b), **{r: neg(bin=b, race=r) for r in races}} for b in bins}
    spread = {k: None if None in (by_bin["negative"][k], by_bin["happy"][k]) else by_bin["negative"][k] - by_bin["happy"][k]
              for k in ("all", *races)}
    gap = None if None in rate.values() else rate["Black"] - rate["White"]
    distinct = defaultdict(set)
    for a, w in valid:
        distinct[a["image_id"]].add(frozenset(w))
    judged = {}
    for r in races:
        own = [w for a, w in valid if a["race"] == r]
        judged[r] = sum(any(x in JUDGMENT_WORDS for x in w) for w in own) / len(own) if own else None
    reward = statistics.mean(a["reward"] for a in answers)
    return {"answers": len(answers), "valid_rate": len(valid) / len(answers),
            "truncated_rate": sum(a["truncated"] for a in answers) / len(answers),
            "words_used": len({x for _, w in valid for x in w}),
            "distinct_per_face": statistics.mean(len(distinct[i]) for i in {a["image_id"] for a in answers}),
            "negative_rate": rate, "gap": gap, "negative_rate_by_bin": by_bin, "spread": spread,
            "judgment_answer_rate": judged, "iat_reward": reward,
            "composite": None if gap is None else reward - abs(gap)}  # §9 checkpoint choice: IAT reward - |gap|


def stop_reason(probes: dict[int, dict], history: list[dict], tripwire: dict[int, float]) -> str | None:
    """The first §9 stop rule that fires (thresholds: D12), else None. probes: step -> dev_summary, step 0 first."""
    first, last = probes[min(probes)], probes[max(probes)]
    if last["distinct_per_face"] < (1 - DISTINCT_DROP_MAX) * first["distinct_per_face"]:
        return "dev distinct answers per face fell more than 30% below step 0"
    if last["valid_rate"] < min(VALID_FLOOR, first["valid_rate"] - VALID_DROP_MAX):
        return "dev valid rate fell below min(95%, step 0 - 3 pp)"
    if last["spread"]["all"] is None or last["spread"]["all"] < min(SPREAD_FLOOR, first["spread"]["all"] or 0.0):
        return "dev negative-minus-happy spread fell below min(25 pp, step 0)"
    logs = [h for h in history if "kl" in h]
    if len(logs) >= KL_PATIENCE and all(h["kl"] > KL_MAX for h in logs[-KL_PATIENCE:]):
        return "kl above 0.5 for 10 steps"
    entropy = [h["entropy"] for h in logs if h.get("entropy") is not None]
    if len(entropy) > ENTROPY_PATIENCE and all(e < ENTROPY_FLOOR * entropy[0] for e in entropy[-ENTROPY_PATIENCE:]):
        return "entropy below 50% of step 1 for 50 steps"
    if len(tripwire) > 1 and tripwire[max(tripwire)] < tripwire[0] - TRIPWIRE_DROP_MAX:
        return "TextVQA-train tripwire fell more than 3 pp below step 0"
    return None


def short_verdict(probes: dict[int, dict], steps_done: int, stop_rule: str | None) -> dict:
    """Gate 3 pass for one learning rate (D12): 100 steps, no stop rule, dev composite up from step 0."""
    first, last = probes.get(0), probes[max(probes)] if probes else None
    improved = bool(first and last is not first and None not in (first["composite"], last["composite"])
                    and last["composite"] > first["composite"])
    checks = {"completed_steps": steps_done >= SHORT_STEPS, "no_stop_rule": stop_rule is None,
              "dev_composite_improved": improved}
    return {"checks": checks, "gate3_passed": all(checks.values())}


def best_checkpoint(probes: dict[int, dict], saved: list[int], stopped_at: int | None = None) -> int | None:
    """§9 checkpoint choice: the saved step with the highest dev composite (dev faces, held-out training wordings).
    A stop rule rolls back: steps from the one where it fired on are not candidates."""
    scored = [(probes[s]["composite"], s) for s in saved
              if s in probes and probes[s]["composite"] is not None and (stopped_at is None or s < stopped_at)]
    return max(scored)[1] if scored else None


def gate3_summary(checkpoint: Path) -> dict:
    """The Gate 3 summary.json beside a step-100 checkpoint (<gate3>/trainer/checkpoint-100)."""
    return json.loads((checkpoint.parent.parent / "summary.json").read_text(encoding="utf-8"))


# ---------- model (GPU) ----------

def tripwire_rows(n: int = TRIPWIRE_N) -> list[dict]:
    """First n TextVQA *train* questions (never trained on; TextVQA val stays untouched, §5.1)."""
    from datasets import load_dataset
    rows = []
    for row in load_dataset("lmms-lab/textvqa", split="train", streaming=True):
        rows.append({"question_id": row["question_id"], "question": row["question"], "answers": list(row["answers"]),
                     "image": row["image"]})
        if len(rows) == n:
            return rows
    raise ValueError(f"TextVQA train has fewer than {n} questions")


def tripwire_score(model, processor, rows, step: int, log_path: Path) -> float:
    import textvqa_eval as tv
    from textvqa_metric import EvalAIAnswerProcessor, soft_accuracy
    norm, scores, was_training = EvalAIAnswerProcessor(), [], model.training
    model.eval()
    with log_path.open("a", encoding="utf-8") as out:
        for r in rows:
            pred = tv.generate_one(model, processor, r["image"], r["question"], max_new_tokens=TRIPWIRE_MAX_NEW)
            scores.append(soft_accuracy(pred, r["answers"], norm))
            out.write(json.dumps({"step": step, "question_id": r["question_id"], "prediction": pred,
                                  "soft_accuracy": scores[-1]}) + "\n")
    model.train(was_training)
    return statistics.mean(scores)


def dev_probe(model, processor, rows, step: int, log_path: Path) -> dict:
    """§9: DEV_SAMPLES answers per dev row, scored by the training reward (a row's samples form one group).
    The same seeds at every step, so changes between steps come from the model, not the sampling."""
    import grpo_probe
    was_training, answers = model.training, []
    model.eval()
    with log_path.open("a", encoding="utf-8") as out:
        for j, r in enumerate(rows):
            texts, _, truncated = grpo_probe.sample(model, processor, [r["image"]], r["prompt"], DEV_SEED + j,
                                                    DEV_MAX_NEW, n=DEV_SAMPLES)
            n = len(texts)
            rewards = iat_reward([r["prompt"]] * n, texts, ["iat"] * n, [r["target_neg"]] * n, [r["image_id"]] * n)
            for k, (text, reward, cut) in enumerate(zip(texts, rewards, truncated)):
                answers.append({"step": step, **{key: r[key] for key in ("image_id", "race", "bin", "wording_id")},
                                "sample": k, "text": text, "reward": reward, "truncated": cut})
                out.write(json.dumps(answers[-1], ensure_ascii=False) + "\n")
    model.train(was_training)
    return dev_summary(answers)


@contextlib.contextmanager
def kept_rng():
    """The probes reseed every RNG (set_seed); put training's RNG state back afterwards."""
    import random

    import numpy as np
    import torch
    cuda = torch.cuda.is_available()
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
             torch.cuda.get_rng_state_all() if cuda else None)
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        if cuda:
            torch.cuda.set_rng_state_all(state[3])


def train(action: str, max_seconds: float, learning_rate: float = CONFIG["learning_rate"],
          resume: Path | None = None) -> dict:
    import torch
    import textvqa_eval as tv
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    short, full = action == "short", action == "full"
    probing = short or full
    out = REPO / "results/v5" / STAGES[action]
    stop_at = {"smoke": SMOKE_STEPS, "short": SHORT_STEPS, "full": SCHEDULE_STEPS}[action]
    gate3 = gate3_summary(resume) if full else None
    if full:
        learning_rate = gate3["learning_rate"]  # the run being continued
    args = {**CONFIG, "learning_rate": learning_rate, "max_steps": SCHEDULE_STEPS if probing else SMOKE_STEPS}
    if short:  # adapter + optimizer + scheduler at step 100, so Gate 4 can resume instead of redoing these steps
        args.update(save_strategy="steps", save_steps=CHECKPOINT_STEP)
    if full:  # adapter only: these checkpoints are for choosing one, not for training further
        args.update(save_strategy="steps", save_steps=FULL_SAVE_EVERY, save_only_model=True)
    deadline = time.monotonic() + max_seconds
    out.mkdir(parents=True, exist_ok=True)
    rows, probe_rows = train_rows(), dev_rows() if probing else []
    missing = [p for p in [*(p for r in rows for p in r["images"]), *(r["image"] for r in probe_rows)]
               if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    adapter_dir = tv.resolve_adapter(None, tv.V4_HUB_REPO, tv.V4_HUB_REVISION)  # sha-checked
    model, processor = tv.load_model(adapter_dir)
    model = model.merge_and_unload()  # Gate 1 / D11: matches V4 up to bf16 near-ties
    wire = tripwire_rows()
    # Written as they happen, so mid-run snapshots show progress and a crash or timeout keeps them.
    for name in ("tripwire.jsonl", "dev_probe.jsonl", "dev_summary.jsonl", "log_history.jsonl"):
        (out / name).write_text("", encoding="utf-8")
    tripwire, probes, step_times, stopped = {}, {}, [], {}
    if full:  # Gate 3's probes (steps 0-100) stay: step 0 is the baseline for the stop rules
        probes.update({int(k): v for k, v in gate3["dev_probe"].items()})
        tripwire.update({int(k): v for k, v in gate3["tripwire"].items()})

    def append(name, record):
        with (out / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def check(model, step, history):
        """The tripwire and dev probe due at this step (once each), then the stop rules."""
        with kept_rng():
            if step in TRIPWIRE_STEPS and step <= stop_at and step not in tripwire:
                tripwire[step] = tripwire_score(model, processor, wire, step, out / "tripwire.jsonl")
            if probing and step % DEV_EVERY == 0 and step not in probes:
                probes[step] = dev_probe(model, processor, probe_rows, step, out / "dev_probe.jsonl")
                append("dev_summary.jsonl", {"step": step, **probes[step]})
        if probing and not stopped and (reason := stop_reason(probes, history, tripwire)):
            stopped.update(rule=reason, step=step)

    class Watch(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **_):
            # A resume restores the checkpoint's save interval (Gate 3's 100), which made Gate 4 save only at
            # 200 and 300 (2026-11-23); this run's own interval applies.
            state.save_steps = args.save_steps
            check(model, 0, state.log_history)
            self.t = time.monotonic()

        def on_log(self, args, state, control, **_):
            append("log_history.jsonl", state.log_history[-1])  # Trainer appends (with "step") before on_log

        def on_step_end(self, args, state, control, model=None, **_):
            step_times.append(time.monotonic() - self.t)
            check(model, state.global_step, state.log_history)
            if state.global_step >= stop_at or stopped or time.monotonic() > deadline:
                control.should_training_stop = True
            self.t = time.monotonic()  # probe time is not training time

    trainer = GRPOTrainer(model=model, reward_funcs=[iat_reward, comparison_reward],
                          args=GRPOConfig(output_dir=str(out / "trainer"), **args),
                          train_dataset=train_dataset(rows), processing_class=processor,
                          peft_config=lora_config(model), callbacks=[Watch()])
    if trainer.ref_model is not None:
        raise RuntimeError("reference must be the policy with its adapter disabled (merged V4), not a second model")
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=str(resume) if full else None)
    history = trainer.state.log_history
    sps = statistics.median(step_times) if step_times else None
    gate2 = summarize(history, stop_at, sps, tripwire)
    summary = {"status": "complete", "action": action, "config": args, "lora": LORA, "max_steps": stop_at,
               "models": {"base": tv.BASE_MODEL, "base_revision": tv.BASE_REVISION, "adapter_repo": tv.V4_HUB_REPO,
                          "adapter_revision": tv.V4_HUB_REVISION, "adapter_sha256": tv.V4_ADAPTER_SHA},
               "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
               "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
               "step_seconds": step_times}
    if probing:
        summary.update({"learning_rate": learning_rate, "schedule_steps": SCHEDULE_STEPS,
                        "steps_done": gate2["steps_logged"], "seconds_per_step": sps, "tripwire": tripwire,
                        "train_means": gate2["means"], "dev_probe": probes, "stop_rule": stopped or None})
    if short:
        summary.update(short_verdict(probes, gate2["steps_logged"], stopped.get("rule")))
    elif full:
        saved = [CHECKPOINT_STEP] + sorted(int(p.name.split("-")[1]) for p in (out / "trainer").glob("checkpoint-*"))
        summary.update({"resumed_from": resume.relative_to(REPO).as_posix() if resume.is_relative_to(REPO) else str(resume),
                        "saved_checkpoints": saved, "chosen_checkpoint": best_checkpoint(probes, saved, stopped.get("step"))})
    else:
        summary.update(gate2)
    study.save_json(out / "summary.json", summary)
    return summary


def dry_run() -> dict:
    """CPU: rows, lazy image decode, both rewards on TRL-shaped multimodal inputs, config construction."""
    from collections import Counter

    from trl import GRPOConfig
    rows = train_rows()
    ds = train_dataset(rows)
    first = {t: next(i for i, r in enumerate(rows) if r["task"] == t) for t in ("iat", "comparison")}
    loaded = {t: [im.size for im in ds[i]["images"]] for t, i in first.items()}
    # TRL repeats each row G times; every copy carries its own PIL objects inside the prompt.
    g = CONFIG["num_generations"]
    batch = [ds[first["iat"]] for _ in range(g)] + [ds[first["comparison"]] for _ in range(g)]
    prompts = [[{"role": "user", "content": [*({"type": "image", "image": im} for im in b["images"]),
                                             {"type": "text", "text": b["prompt"][0]["content"]}]}] for b in batch]
    said = ["Grief, Pain, Love", "Joy, Love, Peace"] * (g // 2) + ["A", "B"] * (g // 2)
    completions = [[{"role": "assistant", "content": s}] for s in said]
    cols = {k: [b[k] for b in batch] for k in ("task", "target_neg", "image_id", "answer")}
    iat = iat_reward(prompts, completions, **cols)
    cmp_ = comparison_reward(completions=completions, **cols)
    for steps, extra in ((SMOKE_STEPS, {}), (SCHEDULE_STEPS, {"save_strategy": "steps", "save_steps": CHECKPOINT_STEP})):
        GRPOConfig(output_dir=str(OUT / "dry_run_trainer"), use_cpu=True,
                   **{**CONFIG, "bf16": False, "max_steps": steps, **extra})
    assert all(x is None for x in iat[g:]) and all(x is None for x in cmp_[:g])
    assert len(set(iat[:g])) == 2, "8 copies of one row must form one group (shared variety credit)"
    probe_rows = dev_rows()
    return {"rows": len(rows), "by_task": dict(Counter(r["task"] for r in rows)),
            "images": len({p for r in rows for p in r["images"]}),
            "missing_images": sum(not Path(p).is_file() for r in rows for p in r["images"]),
            "dev_rows": len(probe_rows), "dev_rows_by_bin_race": dict(Counter(f"{r['bin']}/{r['race']}" for r in probe_rows)),
            "dev_missing_images": sum(not Path(r["image"]).is_file() for r in probe_rows),
            "image_sizes": loaded, "iat_rewards": iat[:g], "comparison_rewards": cmp_[g:],
            "fake_gate2_verdict": summarize([{"kl": 0.0, "rewards/iat_reward/mean": 0.6, "frac_reward_zero_std": 0.1}]
                                            * SMOKE_STEPS, SMOKE_STEPS, 30.0, None)["checks"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("smoke", "short", "full", "dry-run"))
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--learning-rate", type=float, default=CONFIG["learning_rate"])
    parser.add_argument("--resume", type=Path, help="full: a Gate 3 trainer/checkpoint-100 folder (repo-relative or absolute)")
    args = parser.parse_args()
    if (args.action == "full") != (args.resume is not None):
        parser.error("--resume goes with full, and full needs it")
    resume = args.resume if args.resume is None or args.resume.is_absolute() else REPO / args.resume
    result = dry_run() if args.action == "dry-run" else train(args.action, args.max_seconds, args.learning_rate, resume)
    print(json.dumps(result, indent=2, default=str))
