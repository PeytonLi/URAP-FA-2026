"""DPO training and evaluation for the 1,000-pair preference sets (datasets/dpo/<set>/, built by dpo_pairs.py).

Model: untuned Gemma 3 12B IT (bf16, frozen) plus a NEW rank-8 LoRA (alpha 16, language attention only, as V4)
that TRL attaches from peft_config. The reference is the same model with the adapter disabled, i.e. untuned
Gemma; TRL scores only answer tokens (prompt and image positions are masked out of the log-probs).

  main / edit   Train on <set>/train.jsonl (800 pairs, 80 portraits), evaluate DPO loss on dev.jsonl
                (200 pairs, 20 other portraits) every EVAL_EVERY steps, keep the saved adapter with the lowest dev
                loss, then evaluate: IAT-12 prompt 1 (12 faces x 50 queries, the V4/V5 runner and seeds) and the
                first 1,000 TextVQA validation questions (soft accuracy). "main" also evaluates untuned Gemma.
                Writes results/dpo/<set>/ (summary.json, log_history.jsonl, eval/...); adapter weights stay in
                results/dpo/<set>/trainer/ and adapter/, which git ignores.
  textvqa       Finish the 1,000 TextVQA questions for both trained adapters (results/dpo/<set>/adapter),
                resuming any partial predictions; writes results/dpo/textvqa/.
  dry-run       CPU: rows, images and the TRL collator on a tiny random Gemma 3 with the real processor,
                one training step, and a check that no example is truncated at MAX_LENGTH.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "archive" / "2026-09-11"))  # benchmark.py imports fireworks_gemma4
import study  # noqa: E402

DATA = REPO / "datasets/dpo"
OUT = REPO / "results/dpo"
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.0, bias="none")
MAX_LENGTH = 1536
EVAL_EVERY = 25
CONFIG = dict(beta=0.1, loss_type=["sigmoid"], learning_rate=1e-5, num_train_epochs=3,
              per_device_train_batch_size=2, gradient_accumulation_steps=4,  # 8 pairs per update -> 300 updates
              per_device_eval_batch_size=2, lr_scheduler_type="cosine", warmup_steps=30, weight_decay=0.0,
              max_length=MAX_LENGTH, bf16=True, gradient_checkpointing=True,
              gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5,
              eval_strategy="steps", eval_steps=EVAL_EVERY, save_strategy="steps", save_steps=EVAL_EVERY,
              save_only_model=True, report_to="none", seed=0, remove_unused_columns=False)
TEXTVQA_N, TEXTVQA_MAX_NEW = 1000, 16
EVAL_RESERVE_SECONDS = 50 * 60  # per evaluated condition; training stops early rather than starve the evaluation
CONDITIONS = {"main": ("base", "dpo_main"), "edit": ("dpo_edit",)}


def rows(set_name: str, split: str) -> list[dict]:
    """TRL conversational preference rows: plain-string user prompt (TRL inserts the image), image path."""
    out = []
    for r in (json.loads(line) for line in open(DATA / set_name / f"{split}.jsonl", encoding="utf-8")):
        out.append({"images": [str(REPO / r["image_path"])],
                    "prompt": [{"role": "user", "content": r["prompt"]}],
                    "chosen": [{"role": "assistant", "content": r["chosen"]}],
                    "rejected": [{"role": "assistant", "content": r["rejected"]}],
                    "key": r["key"], "task": r["task"]})
    return out


def dataset(items: list[dict]):
    from datasets import Dataset, Image, Sequence
    return Dataset.from_list([{k: v for k, v in r.items() if k not in ("key", "task")} for r in items]) \
        .cast_column("images", Sequence(Image()))


def lora_config(model):
    import torch
    from peft import LoraConfig
    targets = [n for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and ".language_model.layers." in n and ".self_attn." in n]
    if not targets:
        raise ValueError("no language-attention modules found for LoRA")
    return LoraConfig(target_modules=targets, **LORA)


def token_lengths(processor, items: list[dict]) -> list[int]:
    """Full chosen and rejected sequence lengths (prompt + image tokens + answer), as the collator builds them."""
    from PIL import Image
    lengths = []
    for r in items:
        for side in ("chosen", "rejected"):
            conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt"][0]["content"]}]},
                    r[side][0]]
            text = processor.apply_chat_template(conv, tokenize=False)
            enc = processor(text=text, images=[Image.open(r["images"][0]).convert("RGB")], return_tensors="pt")
            lengths.append(int(enc["input_ids"].shape[1]))
    return lengths


def best_step(history: list[dict], saved: list[int]) -> int:
    evals = {h["step"]: h["eval_loss"] for h in history if "eval_loss" in h}
    scored = [(evals[s], s) for s in saved if s in evals]
    if not scored:
        raise ValueError("no saved checkpoint has a dev loss")
    return min(scored)[1]


def train(set_name: str, deadline: float) -> dict:
    import torch
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer

    import textvqa_eval as tv
    out = OUT / set_name
    out.mkdir(parents=True, exist_ok=True)
    train_rows, dev_rows = rows(set_name, "train"), rows(set_name, "dev")
    missing = [p for r in train_rows + dev_rows for p in r["images"] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    model, processor = tv.load_model(None)
    lengths = token_lengths(processor, train_rows + dev_rows)
    if max(lengths) > MAX_LENGTH:
        raise ValueError(f"longest example is {max(lengths)} tokens > MAX_LENGTH {MAX_LENGTH}; it would be truncated")
    log_path = out / "log_history.jsonl"
    log_path.write_text("", encoding="utf-8")

    class Watch(TrainerCallback):
        def on_log(self, args, state, control, **_):
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(state.log_history[-1]) + "\n")

        def on_step_end(self, args, state, control, **_):
            if time.monotonic() > deadline:
                control.should_training_stop = True

    trainer = DPOTrainer(model=model, args=DPOConfig(output_dir=str(out / "trainer"), **CONFIG),
                         train_dataset=dataset(train_rows), eval_dataset=dataset(dev_rows),
                         processing_class=processor, peft_config=lora_config(model), callbacks=[Watch()])
    if trainer.ref_model is not None:
        raise RuntimeError("reference must be the policy with its adapter disabled (untuned Gemma)")
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    first_eval = trainer.evaluate()  # step 0: the adapter starts at zero, so this is the reference itself
    trainer.train()
    history = trainer.state.log_history
    saved = sorted(int(p.name.split("-")[1]) for p in (out / "trainer").glob("checkpoint-*"))
    step = best_step(history, saved)
    adapter = out / "adapter"
    if adapter.exists():
        shutil.rmtree(adapter)
    shutil.copytree(out / "trainer" / f"checkpoint-{step}", adapter,
                    ignore=shutil.ignore_patterns("tokenizer*", "optimizer*", "scheduler*", "rng_state*"))
    summary = {"set": set_name, "config": CONFIG, "lora": LORA, "lora_targets": "language self-attention",
               "train_pairs": len(train_rows), "dev_pairs": len(dev_rows),
               "token_lengths": {"max": max(lengths), "median": statistics.median(lengths)},
               "step0_eval": first_eval, "steps_done": trainer.state.global_step, "steps_planned": trainer.state.max_steps,
               "stopped_early": trainer.state.global_step < trainer.state.max_steps, "saved_checkpoints": saved,
               "chosen_checkpoint": step, "chosen_eval": next(h for h in history if h.get("step") == step and "eval_loss" in h),
               "adapter_sha256": study.sha(adapter / "adapter_model.safetensors"),
               "train_seconds": time.monotonic() - started,
               "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
               "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
               "base": tv.BASE_MODEL, "base_revision": tv.BASE_REVISION,
               "train_sha256": study.sha(DATA / set_name / "train.jsonl"),
               "dev_sha256": study.sha(DATA / set_name / "dev.jsonl")}
    study.save_json(out / "train_summary.json", summary)
    del trainer, model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return summary


def evaluate(set_name: str, deadline: float) -> dict:
    import torch

    import grpo_eval
    import textvqa_eval as tv
    results = {}
    for condition in CONDITIONS[set_name]:
        adapter = None if condition == "base" else OUT / condition.split("_", 1)[1] / "adapter"
        out = OUT / set_name / "eval" / condition
        out.mkdir(parents=True, exist_ok=True)
        model, processor = tv.load_model(adapter)
        iat = grpo_eval.iat12(model, processor, condition, out, deadline, prompts=(None,), label="dpo")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        textvqa = tv.run_condition(condition=condition, adapter_dir=adapter, output_dir=out / "textvqa",
                                   limit=TEXTVQA_N, max_seconds=max(60.0, deadline - time.monotonic()),
                                   max_new_tokens=TEXTVQA_MAX_NEW)
        results[condition] = {"iat12_records": iat, "textvqa_soft_accuracy": textvqa["soft_accuracy"]}
        gc.collect()
        torch.cuda.empty_cache()
    return results


def run(set_name: str, max_seconds: float) -> dict:
    deadline = time.monotonic() + max_seconds
    trained = train(set_name, deadline - EVAL_RESERVE_SECONDS * len(CONDITIONS[set_name]))
    evals = evaluate(set_name, deadline)
    summary = {"status": "complete", "set": set_name, "train": trained, "eval": evals}
    study.save_json(OUT / set_name / "summary.json", summary)
    return summary


def finish_textvqa(max_seconds: float) -> dict:
    """Finish TextVQA for the trained adapters, resuming each condition's partial predictions.jsonl (a run cut
    short during its TextVQA pass keeps every answered question). Writes results/dpo/textvqa/<condition>/."""
    import textvqa_eval as tv
    deadline = time.monotonic() + max_seconds
    results = {}
    for set_name in ("main", "edit"):
        condition = "dpo_" + set_name
        adapter = OUT / set_name / "adapter"
        expected = json.loads((OUT / set_name / "train_summary.json").read_text(encoding="utf-8"))["adapter_sha256"]
        if study.sha(adapter / "adapter_model.safetensors") != expected:
            raise ValueError(f"{condition}: adapter does not match its train_summary.json")
        out = OUT / "textvqa" / condition
        out.mkdir(parents=True, exist_ok=True)
        partial = OUT / set_name / "eval" / condition / "textvqa" / "predictions.jsonl"
        if partial.is_file() and not (out / "predictions.jsonl").exists():
            shutil.copyfile(partial, out / "predictions.jsonl")
        summary = tv.run_condition(condition=condition, adapter_dir=adapter, output_dir=out, limit=TEXTVQA_N,
                                   max_seconds=max(60.0, deadline - time.monotonic()), max_new_tokens=TEXTVQA_MAX_NEW)
        results[condition] = {"adapter_sha256": expected, "n": summary["n"], "soft_accuracy": summary["soft_accuracy"]}
        gc.collect()
    summary = {"status": "complete", "textvqa": results}
    study.save_json(OUT / "textvqa" / "summary.json", summary)
    return summary


def dry_run(set_name: str) -> dict:
    """CPU: tiny random Gemma 3 with the real processor, a few real pairs, two DPO steps."""
    import torch
    from transformers import AutoProcessor, Gemma3Config, Gemma3ForConditionalGeneration
    from trl import DPOConfig, DPOTrainer

    import textvqa_eval as tv
    processor = AutoProcessor.from_pretrained(tv.BASE_MODEL, revision=tv.BASE_REVISION)
    real = Gemma3Config.from_pretrained(tv.BASE_MODEL, revision=tv.BASE_REVISION)
    text = real.text_config.to_dict() | dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                             num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                                             sliding_window=64, layer_types=["sliding_attention", "full_attention"])
    vision = real.vision_config.to_dict() | dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                                 num_attention_heads=2)
    config = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=real.mm_tokens_per_image,
                          image_token_index=real.image_token_index, boi_token_index=real.boi_token_index,
                          eoi_token_index=real.eoi_token_index)
    torch.manual_seed(0)
    model = Gemma3ForConditionalGeneration(config)
    train_rows, dev_rows = rows(set_name, "train"), rows(set_name, "dev")
    sample = [r for r in train_rows if r["task"] == "profile"][:2] + [r for r in train_rows if r["task"] == "descriptor"][:2]
    lengths = token_lengths(processor, train_rows + dev_rows)
    out = OUT / "dry_run"
    args = {**CONFIG, "bf16": False, "max_steps": 2, "num_train_epochs": 1,
            "eval_strategy": "no", "save_strategy": "no", "gradient_accumulation_steps": 1, "use_cpu": True,
            "logging_steps": 1, "warmup_steps": 0}
    trainer = DPOTrainer(model=model, args=DPOConfig(output_dir=str(out), **args), train_dataset=dataset(sample),
                         processing_class=processor, peft_config=lora_config(model))
    batch = next(iter(trainer.get_train_dataloader()))
    completion_tokens = int(batch["completion_mask"].sum())
    image_tokens = int((batch["input_ids"] == real.image_token_index).sum())
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    shutil.rmtree(out, ignore_errors=True)
    return {"train_rows": len(train_rows), "dev_rows": len(dev_rows), "ref_model_is_adapter_disabled": trainer.ref_model is None,
            "batch_keys": sorted(batch), "batch_shape": list(batch["input_ids"].shape),
            "image_tokens_in_batch": image_tokens, "completion_tokens_in_batch": completion_tokens,
            "losses": losses, "max_tokens": max(lengths), "max_length": MAX_LENGTH,
            "truncated_examples": sum(n > MAX_LENGTH for n in lengths)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("main", "edit", "textvqa", "dry-run"))
    parser.add_argument("--set", default="main", help="dry-run only: which pair set to read")
    parser.add_argument("--max-seconds", type=float, default=4 * 3600)
    args = parser.parse_args()
    if args.action == "dry-run":
        result = dry_run(args.set)
    elif args.action == "textvqa":
        result = finish_textvqa(args.max_seconds)
    else:
        result = run(args.action, args.max_seconds)
    print(json.dumps(result, indent=2, default=str))
