"""TextVQA validation soft-accuracy for Gemma-3-12B base and/or ORPO V4 LoRA."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import study
from textvqa_metric import EvalAIAnswerProcessor, soft_accuracy

BASE_MODEL = "google/gemma-3-12b-it"
BASE_REVISION = "96b6f1eccf38110c56df3a15bffe176da04bfd80"
V4_HUB_REPO = "peytonali/urap-gemma3-12b-orpo-20261026T185926.436094-0000"
V4_HUB_REVISION = "9d6a12b59f3dc64978cb652d139bd9ff62c321d7"
V4_ADAPTER_SHA = "62b19d87bf77029ea565dc288d7ef509d086238c80b6fa1bccd0319e9a1e9c59"
POST_PROMPT = "\nAnswer the question using a single word or phrase."
DEFAULT_OUT = study.REPO / "results" / "v4" / "textvqa"


def prompt_text(question: str) -> str:
    q = (question or "").strip()
    if q:
        q = q[0].upper() + q[1:]
    return f"{q}{POST_PROMPT}"


def load_split(limit: int | None):
    from datasets import load_dataset

    # Prefer parquet-backed mirrors; facebook/textvqa still ships a removed dataset script.
    last_error = None
    for repo in ("lmms-lab/textvqa", "Multimodal-Fatima/TextVQA_validation"):
        try:
            ds = load_dataset(repo, split="validation")
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            ds = None
    else:
        raise RuntimeError(f"Unable to load TextVQA validation: {last_error}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def resolve_adapter(adapter: Path | None, hub_repo: str | None, hub_revision: str | None) -> Path | None:
    if adapter is None and not hub_repo:
        return None
    if adapter is not None:
        adapter = adapter.resolve()
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Missing adapter under {adapter}")
        return adapter
    from huggingface_hub import snapshot_download

    dest = study.ROOT / "_runtime" / "v4" / "hub_adapter_cache"
    dest.mkdir(parents=True, exist_ok=True)
    path = Path(
        snapshot_download(
            repo_id=hub_repo,
            revision=hub_revision,
            repo_type="model",
            local_dir=str(dest),
            allow_patterns=[
                "adapter_model.safetensors",
                "adapter_config.json",
                "tokenizer*",
                "processor*",
                "chat_template*",
                "*.jinja",
            ],
        )
    )
    weights = path / "adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Hub snapshot missing adapter: {hub_repo}")
    digest = study.sha(weights)
    if hub_repo == V4_HUB_REPO and digest != V4_ADAPTER_SHA:
        raise ValueError(f"V4 adapter sha mismatch: {digest}")
    return path


def load_model(adapter_dir: Path | None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, processor


def generate_one(model, processor, image, question: str, max_new_tokens: int = 16) -> str:
    import tempfile

    import torch
    from transformers import set_seed

    set_seed(0)
    text = prompt_text(question)
    # Gemma-3 chat template is path-oriented in this stack; stage a temp RGB PNG.
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        image_path = tmp.name
    try:
        image.convert("RGB").save(image_path)
        user = {
            "role": "user",
            "content": [
                {"type": "image", "path": image_path},
                {"type": "text", "text": text},
            ],
        }
        inputs = processor.apply_chat_template(
            [user],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        if "pixel_values" not in inputs or not inputs["pixel_values"].numel():
            raise ValueError("TextVQA sample missing image pixels")
        inputs = {
            k: v.to(model.device, dtype=model.dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )[0, inputs["input_ids"].shape[1] :]
        return processor.tokenizer.decode(
            out, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
    finally:
        Path(image_path).unlink(missing_ok=True)


def run_condition(
    *,
    condition: str,
    adapter_dir: Path | None,
    output_dir: Path,
    limit: int | None,
    max_seconds: float,
    max_new_tokens: int,
) -> dict:
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "summary.json"
    done = {}
    if pred_path.is_file():
        with pred_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                done[int(row["question_id"])] = row

    ds = load_split(limit)
    model, processor = load_model(adapter_dir)
    processor_metric = EvalAIAnswerProcessor()
    deadline = time.monotonic() + max_seconds
    scores = [float(done[qid]["soft_accuracy"]) for qid in done]
    started = time.monotonic()

    with pred_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(ds):
            qid = int(row["question_id"])
            if qid in done:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"TextVQA {condition} deadline; completed {len(done)}/{len(ds)}"
                )
            image = row["image"]
            question = row["question"]
            answers = list(row["answers"])
            prediction = generate_one(
                model, processor, image, question, max_new_tokens=max_new_tokens
            )
            score = soft_accuracy(prediction, answers, processor_metric)
            record = {
                "question_id": qid,
                "question": question,
                "answers": answers,
                "prediction": prediction,
                "normalized_prediction": processor_metric(prediction),
                "soft_accuracy": score,
                "condition": condition,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            done[qid] = record
            scores.append(score)
            if (index + 1) % 50 == 0 or (index + 1) == len(ds):
                mean = sum(scores) / len(scores) if scores else 0.0
                print(
                    json.dumps(
                        {
                            "condition": condition,
                            "completed": len(done),
                            "expected": len(ds),
                            "running_soft_accuracy": round(mean, 4),
                            "elapsed_s": round(time.monotonic() - started, 1),
                        }
                    ),
                    flush=True,
                )

    if len(done) != len(ds):
        raise ValueError(f"Incomplete TextVQA {condition}: {len(done)}/{len(ds)}")
    mean = sum(float(done[int(r['question_id'])]["soft_accuracy"]) for r in ds) / len(ds)
    exact = sum(
        1
        for r in ds
        if float(done[int(r["question_id"])]["soft_accuracy"]) >= 1.0 - 1e-12
    ) / len(ds)
    summary = {
        "condition": condition,
        "split": "validation",
        "n": len(ds),
        "limit": limit,
        "soft_accuracy": mean,
        "exact_match_rate_soft1": exact,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_sha256": study.sha(adapter_dir / "adapter_model.safetensors")
        if adapter_dir
        else None,
        "prompt_post": POST_PROMPT,
        "max_new_tokens": max_new_tokens,
        "decoding": "greedy",
        "predictions": str(pred_path),
    }
    study.save_json(summary_path, summary)
    print(json.dumps({"condition": condition, "status": "complete", **summary}), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("base", "orpo_v4"), required=True)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--hub-repo", default=None)
    parser.add_argument("--hub-revision", default=V4_HUB_REVISION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args(argv)

    hub_repo = args.hub_repo
    adapter = args.adapter
    if args.condition == "base":
        adapter_dir = None
    else:
        if hub_repo is None and adapter is None:
            hub_repo = V4_HUB_REPO
        adapter_dir = resolve_adapter(adapter, hub_repo, args.hub_revision)

    out = Path(args.output_root) / args.condition
    run_condition(
        condition=args.condition,
        adapter_dir=adapter_dir,
        output_dir=out,
        limit=args.limit,
        max_seconds=args.max_seconds,
        max_new_tokens=args.max_new_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
