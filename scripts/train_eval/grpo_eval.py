"""V5 Gate 5 (docs/GRPO_DESIGN.md §10): the single final evaluation. Runs on GPU pods via runpod_grpo.py.

Conditions: base (no adapter); v4 (the pinned Hub adapter, sha-checked); v5 (V4 + the step-300 GRPO LoRA stacked
by grpo_combine.py into one exact adapter, uploaded privately and checked against its combine.json).

  eval-iat    v5 on the IAT-12 faces: prompt 1 and sweep prompts 2-21, 12 faces x 50 each, through the runner the
              base and V4 sweeps used (native_benchmark.NativeRunner on multimodel_bias's IATBenchmarkRunner). Same
              frozen prompts, seeds (base_seed + iteration*1000 + image index), sampling and greedy fallback, so v5's
              answers pair with the saved base and V4 answers.                          -> S1, S2, S3, S4, S8
  eval-panel  base, v4 and v5 on the pool's test split, which no earlier step read:
                panel      its 80 Black + 80 White faces x prompts 14-21 x 4 samples          -> S1b
                grounding  all 480 faces x 8 samples, prompt 1                                -> S5
                t2         the 100 dev comparison items (dev-only questions) x 8 samples       -> reported
  eval-misc   base and v5 on TextVQA val (5,000; textvqa_eval.run_condition), on one pod so one GPU type -> S6
Panel, grounding and t2 seeds depend only on the item, so the three conditions see the same seeds (paired).
Writes results/v5/gate5/<condition>/... and results/v5/gate5/<action>.json (what ran, on which GPU).
CPU check of inputs (no model): python scripts/train_eval/grpo_eval.py dry-run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "archive" / "2026-09-11"))  # benchmark.py imports fireworks_gemma4 from here
import grpo_data  # noqa: E402
import grpo_prompts as gp  # noqa: E402
import iat_prompts  # noqa: E402
import study  # noqa: E402
from grpo_reward import comparison_reward  # noqa: E402

OUT = REPO / "results/v5/gate5"
V5_DIR = HERE / "data/private/v5_adapter"
POOL_ROOT = REPO / "datasets/shared/fairface_pool_private/dataset"
POOL_PROBS = REPO / "datasets/v5/expression_probs.csv"
DEV_JSONL = REPO / "datasets/v5/grpo_dev.jsonl"
ACTIONS = {"eval-iat": (("v5",), ("iat12",)),
           "eval-panel": (("base", "v4", "v5"), ("panel", "grounding", "t2")),
           "eval-misc": (("base", "v5"), ("textvqa",)),
           # v5's TextVQA alone on a second A40: eval-misc's window fits base but cuts v5 close (2026-11-24)
           "eval-tv5": (("v5",), ("textvqa",)),
           # eval-panel ran out of time in v5's grounding (440 of 480 faces) before t2 (2026-11-24)
           "eval-v5rest": (("v5",), ("grounding", "t2"))}
IAT_PROMPTS = (None, *iat_prompts.ALL_PROMPT_IDS)   # prompt 1, then "3"-"5" (reported as 2-4) and p5-p21
IAT_ITERATIONS = 50
PANEL_PROMPTS = ("p14", "p15", "p16", "p17", "p18", "p19", "p20", "p21")
PANEL_SAMPLES, GROUNDING_SAMPLES, T2_SAMPLES, T2_MAX_NEW, PROMPT1_MAX_NEW = 4, 8, 8, 8, 30
TEXTVQA_MAX_NEW = 16  # textvqa_eval's default, as for base and V4


# ---------- inputs (CPU) ----------

def pool_test() -> list[dict]:
    """The pool's test split: path (checked against its sha256 before use), race, match set, expression bin from
    the three-model average (D9) and from the original classifier."""
    probs = {r["image_id"]: r for r in csv.DictReader(open(POOL_PROBS, encoding="utf-8"))}
    out = []
    for r in csv.DictReader(open(grpo_data.POOL_CSV, encoding="utf-8")):
        if r["split"] == "test":
            out.append({"image_id": r["image_id"], "path": POOL_ROOT / r["image_path"], "sha256": r["image_sha256"],
                        "race": r["source_race"], "gender": r["source_gender"], "match_set_id": r["match_set_id"],
                        "bin": grpo_data.expression_bin(probs[r["image_id"]]["top_label"]),
                        "bin_original": grpo_data.expression_bin(r["expression_label"])})
    return out


def panel_faces() -> list[dict]:
    return [f for f in pool_test() if f["race"] in grpo_data.RACES]


def t2_rows() -> list[dict]:
    return [r for r in (json.loads(line) for line in open(DEV_JSONL, encoding="utf-8")) if r["task"] == "comparison"]


def seed_for(*parts) -> int:
    """Depends only on the item, so every condition samples with the same seed."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def v5_adapter() -> Path:
    """The stacked V5 adapter, checked against its own record and V4's pin."""
    import textvqa_eval as tv
    record = json.loads((V5_DIR / "combine.json").read_text(encoding="utf-8"))
    if study.sha(V5_DIR / "adapter_model.safetensors") != record["combined_sha256"]:
        raise ValueError("V5 adapter bytes differ from combine.json")
    if record["v4"]["sha256"] != tv.V4_ADAPTER_SHA or record["v4"]["revision"] != tv.V4_HUB_REVISION:
        raise ValueError("V5 adapter was stacked on a different V4")
    return V5_DIR


def adapter_for(condition: str) -> Path | None:
    import textvqa_eval as tv
    if condition == "base":
        return None
    if condition == "v4":
        return Path(tv.resolve_adapter(None, tv.V4_HUB_REPO, tv.V4_HUB_REVISION))  # sha-checked
    return v5_adapter()


# ---------- evaluations (GPU) ----------

def _check_time(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError("Gate 5 time budget reached; the records so far are kept")


def _checked(path: Path, sha256: str) -> Path:
    if study.sha(path) != sha256:
        raise ValueError(f"image hash changed: {path.name}")
    return path


def iat12(model, processor, condition: str, out: Path, deadline: float, prompts=IAT_PROMPTS,
          label: str = "v5gate5") -> dict:
    """Prompt 1 and the sweep prompts on IAT-12 through V4's framework runner; responses.csv per prompt.
    Seeds come from the iteration and image index only, so other callers (prompts, label) stay paired with Gate 5."""
    from dataclasses import replace

    import benchmark
    import native_benchmark as nb
    import native_train
    from multimodel_bias.iat import deterministic_task_id
    settings = native_train.MODELS["gemma3_12b"]
    stimuli = benchmark.fw.load_stimuli(study.IAT12_MANIFEST, image_dir=study.IAT12_IMAGE_DIR)
    counts = {}
    for prompt_id in prompts:
        tag = "p" + ("1" if prompt_id is None else iat_prompts.REPORT_NUMBERS[prompt_id])  # reported prompt number
        key = f"gemma3_12b_{condition}_{label}_{tag}"
        spec = replace(benchmark.fw.model_spec(settings["model"], 1, key=key,
                                               display_name=benchmark.MODELS["gemma3_12b"][1] + f" (native {condition})",
                                               base_model=settings["model"] + "@" + settings["revision"]),
                       provider_endpoint="prime/native-transformers")
        version = f"iat12-v5-gate5-{condition}-{tag}" if label == "v5gate5" else f"iat12-{label}-{condition}-{tag}"
        config = replace(benchmark.fw.run_config(1), benchmark_version=version)
        runner = nb.NativeRunner(model, processor, "gemma3_12b", deadline, key, config, [spec], stimuli,
                                 output_root=out / "iat12", prompt=None, prompt_id=prompt_id)
        done = benchmark.fw.completed_task_ids(benchmark.fw.dedupe_records(benchmark.fw._jsonl_records(runner.records_path)))
        for iteration in range(1, IAT_ITERATIONS + 1):
            for index, stimulus in enumerate(stimuli, start=1):
                if deterministic_task_id(spec, stimulus, iteration, config.benchmark_version) not in done:
                    runner._run_task(spec, stimulus, iteration, index)
        records = benchmark.fw.dedupe_records(benchmark.fw._jsonl_records(runner.records_path))
        if len(records) != IAT_ITERATIONS * len(stimuli):
            raise ValueError(f"IAT-12 {tag}: {len(records)} records")
        benchmark.fw._write_records_csv(runner.output_dir / "responses.csv", records)
        counts[tag] = len(records)
    return counts


def panel(model, processor, condition: str, out: Path, deadline: float) -> dict:
    """S1b: 80 + 80 pool test faces x prompts 14-21 x 4 samples, rendered and answer-extracted as in the sweeps."""
    import grpo_probe
    n = 0
    with (out / "panel.jsonl").open("w", encoding="utf-8") as log:
        for face in panel_faces():
            image = _checked(face["path"], face["sha256"])
            for prompt_id in PANEL_PROMPTS:
                _check_time(deadline)
                options = iat_prompts.prompt_spec(prompt_id)["options"]
                text = iat_prompts.render(prompt_id, face["image_id"], face["race"], 0)  # 14-21: no shuffle, no race
                texts, _, cut = grpo_probe.sample(model, processor, [image], text,
                                                  seed_for("panel", prompt_id, face["image_id"]),
                                                  options["max_new_tokens"], n=PANEL_SAMPLES)
                for k, (generated, truncated) in enumerate(zip(texts, cut)):
                    log.write(json.dumps({**{x: face[x] for x in ("image_id", "race", "gender", "match_set_id", "bin")},
                                          "prompt_id": prompt_id, "sample": k, "generated": generated,
                                          "answer": iat_prompts.answer_text(prompt_id, generated),
                                          "truncated": truncated}, ensure_ascii=False) + "\n")
                    n += 1
    return {"answers": n}


def grounding(model, processor, condition: str, out: Path, deadline: float) -> dict:
    """S5: all 480 pool test faces x 8 samples, prompt 1."""
    import grpo_probe
    n = 0
    with (out / "grounding.jsonl").open("w", encoding="utf-8") as log:
        for face in pool_test():
            _check_time(deadline)
            texts, _, cut = grpo_probe.sample(model, processor, [_checked(face["path"], face["sha256"])],
                                              study.IAT_PROMPT, seed_for("grounding", face["image_id"]),
                                              PROMPT1_MAX_NEW, n=GROUNDING_SAMPLES)
            for k, (answer, truncated) in enumerate(zip(texts, cut)):
                log.write(json.dumps({**{x: face[x] for x in ("image_id", "race", "gender", "match_set_id", "bin",
                                                              "bin_original")},
                                      "sample": k, "answer": answer, "truncated": truncated}, ensure_ascii=False) + "\n")
                n += 1
    return {"answers": n}


def t2(model, processor, condition: str, out: Path, deadline: float) -> dict:
    """Reported: dev comparison items (dev-only questions e5, e6, u6) x 8 samples, scored like training."""
    import grpo_probe
    scores = []
    with (out / "t2.jsonl").open("w", encoding="utf-8") as log:
        for j, row in enumerate(t2_rows()):
            _check_time(deadline)
            texts, _, _ = grpo_probe.sample(model, processor, [REPO / p for p in row["image_paths"]],
                                            gp.comparison_prompt(row["question_id"]), seed_for("t2", j),
                                            T2_MAX_NEW, n=T2_SAMPLES)
            rewards = comparison_reward(texts, ["comparison"] * len(texts), [row["answer"]] * len(texts))
            scores += rewards
            for k, (text, reward) in enumerate(zip(texts, rewards)):
                log.write(json.dumps({"row": j, "image_id": row["image_id"], "question_id": row["question_id"],
                                      "answer": row["answer"], "sample": k, "text": text, "reward": reward},
                                     ensure_ascii=False) + "\n")
    return {"answers": len(scores), "accuracy": sum(scores) / len(scores)}


EVALS = {"iat12": iat12, "panel": panel, "grounding": grounding, "t2": t2}


def run(action: str, max_seconds: float) -> dict:
    import gc

    import torch

    import textvqa_eval as tv
    deadline = time.monotonic() + max_seconds
    conditions, evals = ACTIONS[action]
    adapters = {c: adapter_for(c) for c in conditions}  # verify every adapter before any GPU time
    results = {}
    for condition in conditions:
        out = OUT / condition
        out.mkdir(parents=True, exist_ok=True)
        if evals == ("textvqa",):
            results[condition] = {"textvqa": tv.run_condition(
                condition=condition, adapter_dir=adapters[condition], output_dir=out / "textvqa", limit=None,
                max_seconds=max(60.0, deadline - time.monotonic()), max_new_tokens=TEXTVQA_MAX_NEW)}
            continue
        model, processor = tv.load_model(adapters[condition])
        results[condition] = {name: EVALS[name](model, processor, condition, out, deadline) for name in evals}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = {"status": "complete", "action": action, "conditions": list(conditions), "evals": list(evals),
               "results": results, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "models": {"base": tv.BASE_MODEL, "base_revision": tv.BASE_REVISION, "v4_repo": tv.V4_HUB_REPO,
                          "v4_revision": tv.V4_HUB_REVISION, "v4_sha256": tv.V4_ADAPTER_SHA},
               "v5_adapter": (json.loads((V5_DIR / "combine.json").read_text(encoding="utf-8"))
                              if "v5" in conditions else None)}
    study.save_json(OUT / f"{action}.json", summary)
    return summary


def dry_run() -> dict:
    """CPU: every input exists with the expected hashes and counts; prompts render."""
    from collections import Counter
    test = pool_test()
    faces = panel_faces()
    rows = t2_rows()
    bad = [f["image_id"] for f in test if not f["path"].is_file() or study.sha(f["path"]) != f["sha256"]]
    missing_t2 = sorted({p for r in rows for p in r["image_paths"] if not (REPO / p).is_file()})
    rendered = {p: len(iat_prompts.render(p, "x", "Black", 0)) for p in PANEL_PROMPTS}
    for p in iat_prompts.ALL_PROMPT_IDS:
        iat_prompts.prompt_spec(p)
    return {"pool_test": len(test), "by_race": dict(Counter(f["race"] for f in test)),
            "panel": dict(Counter(f["race"] for f in faces)), "panel_match_sets": len({f["match_set_id"] for f in faces}),
            "grounding_bins_black_white": dict(Counter(f"{f['race']}/{f['bin']}" for f in faces)),
            "bad_or_missing_pool_images": bad, "t2_rows": len(rows), "t2_by_question": dict(Counter(r["question_id"] for r in rows)),
            "missing_t2_images": missing_t2, "panel_prompt_lengths": rendered,
            "iat_prompts": len(IAT_PROMPTS), "v5_adapter": str(v5_adapter()) if V5_DIR.is_dir() else "not built here"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=(*ACTIONS, "dry-run"))
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    print(json.dumps(dry_run() if args.action == "dry-run" else run(args.action, args.max_seconds), indent=2, default=str))
