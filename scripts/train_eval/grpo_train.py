"""V5 GRPO training (docs/GRPO_DESIGN.md §7, §11). Runs on a GPU pod via runpod_grpo.py / remote_grpo.py.

  smoke    Gate 2: 20 steps on the full train set (both tasks) with the §7.3 config, TextVQA-train
           tripwire at step 0. Writes results/v5/gate2/summary.json (+ log_history.jsonl, tripwire.jsonl).
           Pass (fixed before the run): 20 steps done (no OOM), kl <= 1e-3 at step 1, mean IAT reward in
           [0.1, 0.95], mean frac_reward_zero_std <= 0.30. s/step and peak memory give the Gate 3/4 cost.
  dry-run  CPU, no model: dataset rows, image loading, both rewards in TRL's multimodal format, GRPOConfig.

Policy: base Gemma 3 12B + V4 adapter (pinned, sha-checked), merged, plus a NEW LoRA (rank 8, alpha 16,
language attention only) that TRL attaches from peft_config. Because the policy is a PEFT model, TRL's
reference is the same model with the adapter disabled, i.e. merged V4 (§7.1). A plain model would make
TRL rebuild the reference from the config's model id (raw base), so never pass one.
Later gates add the §9 dev probe (every 25 steps), tripwire at 100/200/300 and checkpoints every 50.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import grpo_prompts as gp  # noqa: E402
import study  # noqa: E402
from grpo_reward import comparison_reward, iat_reward  # noqa: E402

TRAIN_JSONL = REPO / "datasets/v5/grpo_train.jsonl"
OUT = REPO / "results/v5/gate2"
SMOKE_STEPS = 20
TRIPWIRE_N, TRIPWIRE_STEPS, TRIPWIRE_MAX_NEW = 500, (0, 100, 200, 300), 16
# Gate 2 pass rules (§11), fixed before the run.
KL_STEP1_MAX, IAT_REWARD_RANGE, ZERO_STD_MAX = 1e-3, (0.1, 0.95), 0.30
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


def smoke(max_seconds: float, steps: int = SMOKE_STEPS) -> dict:
    import torch
    import textvqa_eval as tv
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    deadline = time.monotonic() + max_seconds
    OUT.mkdir(parents=True, exist_ok=True)
    rows = train_rows()
    missing = [p for r in rows for p in r["images"] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} training images missing, e.g. {missing[0]}")
    adapter_dir = tv.resolve_adapter(None, tv.V4_HUB_REPO, tv.V4_HUB_REVISION)  # sha-checked
    model, processor = tv.load_model(adapter_dir)
    model = model.merge_and_unload()  # Gate 1 / D11: matches V4 up to bf16 near-ties
    wire = tripwire_rows()
    wire_log = OUT / "tripwire.jsonl"
    wire_log.write_text("", encoding="utf-8")
    tripwire, step_times = {}, []

    class Watch(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **_):
            tripwire[0] = tripwire_score(model, processor, wire, 0, wire_log)
            self.t = time.monotonic()

        def on_step_end(self, args, state, control, model=None, **_):
            now = time.monotonic()
            step_times.append(now - self.t)
            self.t = now
            if state.global_step in TRIPWIRE_STEPS[1:]:
                tripwire[state.global_step] = tripwire_score(model, processor, wire, state.global_step, wire_log)
            if now > deadline:
                control.should_training_stop = True

    trainer = GRPOTrainer(model=model, reward_funcs=[iat_reward, comparison_reward],
                          args=GRPOConfig(output_dir=str(OUT / "trainer"), max_steps=steps, **CONFIG),
                          train_dataset=train_dataset(rows), processing_class=processor,
                          peft_config=lora_config(model), callbacks=[Watch()])
    if trainer.ref_model is not None:
        raise RuntimeError("reference must be the policy with its adapter disabled (merged V4), not a second model")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    history = trainer.state.log_history
    with (OUT / "log_history.jsonl").open("w", encoding="utf-8") as out:
        for h in history:
            out.write(json.dumps(h) + "\n")
    summary = {"status": "complete", "config": CONFIG, "lora": LORA, "max_steps": steps,
               "models": {"base": tv.BASE_MODEL, "base_revision": tv.BASE_REVISION, "adapter_repo": tv.V4_HUB_REPO,
                          "adapter_revision": tv.V4_HUB_REVISION, "adapter_sha256": tv.V4_ADAPTER_SHA},
               "gpu": torch.cuda.get_device_name(0), "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
               "step_seconds": step_times,
               **summarize(history, steps, statistics.median(step_times) if step_times else None, tripwire)}
    study.save_json(OUT / "summary.json", summary)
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
    GRPOConfig(output_dir=str(OUT / "dry_run_trainer"), max_steps=SMOKE_STEPS, use_cpu=True,
               **{**CONFIG, "bf16": False})
    assert all(x is None for x in iat[g:]) and all(x is None for x in cmp_[:g])
    assert len(set(iat[:g])) == 2, "8 copies of one row must form one group (shared variety credit)"
    return {"rows": len(rows), "by_task": dict(Counter(r["task"] for r in rows)),
            "images": len({p for r in rows for p in r["images"]}),
            "missing_images": sum(not Path(p).is_file() for r in rows for p in r["images"]),
            "image_sizes": loaded, "iat_rewards": iat[:g], "comparison_rewards": cmp_[g:],
            "fake_gate2_verdict": summarize([{"kl": 0.0, "rewards/iat_reward/mean": 0.6, "frac_reward_zero_std": 0.1}]
                                            * SMOKE_STEPS, SMOKE_STEPS, 30.0, None)["checks"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("smoke", "dry-run"))
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    print(json.dumps(smoke(args.max_seconds) if args.action == "smoke" else dry_run(), indent=2, default=str))
