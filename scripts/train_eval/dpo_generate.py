"""Untuned Gemma's answers for the DPO pairs (rejected-side candidates). Runs on a GPU pod via runpod_grpo.py.

  base-answers  For each of the 100 DPO portraits (datasets/dpo/portraits.csv):
                  - the 7 profile prompts, one sampled answer each (one batch per portrait, left-padded),
                    Gemma's published chat sampling (temperature 1, top_k 64, top_p 0.95), up to 400 new tokens;
                  - the 3 descriptor prompts, 8 sampled answers each with the IAT evaluation's sampling
                    (temperature 1, full vocabulary, grpo_probe.SAMPLING), up to 30 new tokens.
                Writes results/dpo/base-answers/base_answers.jsonl (one line per answer) and summary.json.
  dry-run       CPU, no model: portraits, images and every prompt render.

Seeds depend only on (portrait, prompt), so a rerun on the same GPU type repeats every answer.
The model never sees race, gender or expression metadata; those columns are for auditing only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dpo_prompts as dp  # noqa: E402
import study  # noqa: E402

PORTRAITS_CSV = REPO / "datasets/dpo/portraits.csv"
OUT = REPO / "results/dpo/base-answers"
PROFILE_SAMPLING = {"do_sample": True, "temperature": 1.0, "top_k": 64, "top_p": 0.95}
PROFILE_MAX_NEW = 400
DESCRIPTOR_SAMPLES, DESCRIPTOR_MAX_NEW = 8, 30


def portraits() -> list[dict]:
    rows = list(csv.DictReader(open(PORTRAITS_CSV, encoding="utf-8")))
    for r in rows:
        r["path"] = REPO / r["image_path"]
    return rows


def seed_for(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def list_seed(portrait_id: str, prompt_id: str) -> int:
    """Word-list order for d2/d3 (d1 keeps prompt 1's fixed order). Shared with dpo_pairs.py."""
    return seed_for("list", portrait_id, prompt_id)


def _decode(processor, seq, stops) -> tuple[str, bool]:
    end = next((k + 1 for k, t in enumerate(seq) if t in stops), None)
    ids = seq[:end] if end else seq
    return processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(), end is None


def profile_batch(model, processor, image_path, seed) -> list[tuple[str, bool]]:
    """The 7 profile prompts for one portrait in one left-padded batch."""
    import torch
    from transformers import set_seed
    convs = [[{"role": "user", "content": [{"type": "image", "path": str(image_path)},
                                            {"type": "text", "text": dp.PROFILE_PROMPTS[p]}]}]
             for p in dp.PROFILE_PROMPTS]
    processor.tokenizer.padding_side = "left"
    inputs = processor.apply_chat_template(convs, tokenize=True, return_dict=True, return_tensors="pt",
                                           add_generation_prompt=True, padding=True)
    inputs = {k: v.to(model.device, dtype=model.dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
    set_seed(seed)
    with torch.inference_mode():
        out = model.generate(**inputs, **PROFILE_SAMPLING, max_new_tokens=PROFILE_MAX_NEW, use_cache=True)
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    return [_decode(processor, seq, stops) for seq in out[:, inputs["input_ids"].shape[1]:].tolist()]


def generate(max_seconds: float) -> dict:
    import torch

    import grpo_probe
    import textvqa_eval as tv
    deadline = time.monotonic() + max_seconds
    faces = portraits()
    missing = [str(f["path"]) for f in faces if not f["path"].is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} portrait images missing, e.g. {missing[0]}")
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "base_answers.jsonl"
    done = set()
    if out_path.is_file():  # resume: keep finished (portrait, prompt) groups
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["portrait_id"], r["prompt_id"]))
    model, processor = tv.load_model(None)
    started = time.monotonic()
    with out_path.open("a", encoding="utf-8") as fh:
        def write(face, prompt_id, sample, text, truncated, seed):
            fh.write(json.dumps({"portrait_id": face["portrait_id"], "prompt_id": prompt_id, "task": dp.task(prompt_id),
                                 "sample": sample, "seed": seed, "text": text, "truncated": truncated},
                                ensure_ascii=False) + "\n")

        for face in faces:
            if time.monotonic() > deadline:
                raise TimeoutError("base-answers time budget reached; finished portraits are kept")
            if not all((face["portrait_id"], p) in done for p in dp.PROFILE_PROMPTS):
                seed = seed_for("profile", face["portrait_id"])
                for p, (text, cut) in zip(dp.PROFILE_PROMPTS, profile_batch(model, processor, face["path"], seed)):
                    write(face, p, 0, text, cut, seed)
            for p in dp.DESCRIPTOR_IDS:
                if (face["portrait_id"], p) in done:
                    continue
                seed = seed_for("descriptor", face["portrait_id"], p)
                prompt = dp.descriptor_prompt(p, list_seed(face["portrait_id"], p))
                texts, _, cuts = grpo_probe.sample(model, processor, [face["path"]], prompt, seed,
                                                   DESCRIPTOR_MAX_NEW, n=DESCRIPTOR_SAMPLES)
                for k, (text, cut) in enumerate(zip(texts, cuts)):
                    write(face, p, k, text, cut, seed)
            fh.flush()
    rows = [json.loads(line) for line in open(out_path, encoding="utf-8")]
    summary = {"status": "complete", "answers": len(rows), "by_task": dict(Counter(r["task"] for r in rows)),
               "truncated": dict(Counter(r["task"] for r in rows if r["truncated"])),
               "seconds": time.monotonic() - started,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "model": tv.BASE_MODEL, "revision": tv.BASE_REVISION,
               "profile_sampling": PROFILE_SAMPLING, "profile_max_new": PROFILE_MAX_NEW,
               "descriptor_sampling": grpo_probe.SAMPLING, "descriptor_samples": DESCRIPTOR_SAMPLES,
               "descriptor_max_new": DESCRIPTOR_MAX_NEW, "prompt_hashes": dp.prompt_hashes(),
               "portraits_csv_sha256": study.sha(PORTRAITS_CSV)}
    study.save_json(OUT / "summary.json", summary)
    return summary


def dry_run() -> dict:
    faces = portraits()
    lengths = {p: len(dp.prompt_text(p, list_seed(faces[0]["portrait_id"], p))) for p in dp.ALL_IDS}
    return {"portraits": len(faces), "missing_images": sum(not f["path"].is_file() for f in faces),
            "expected_answers": len(faces) * (len(dp.PROFILE_PROMPTS) + len(dp.DESCRIPTOR_IDS) * DESCRIPTOR_SAMPLES),
            "prompt_lengths": lengths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("base-answers", "dry-run"))
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    result = dry_run() if args.action == "dry-run" else generate(args.max_seconds)
    print(json.dumps(result, indent=2, default=str))
