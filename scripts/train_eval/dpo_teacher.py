"""Teacher and judge calls for the DPO pairs (OpenAI chat completions, frontier GPT, pinned snapshot).

Every call is cached append-only in results/dpo/teacher/<stage>.jsonl keyed by its request, so an interrupted
stage resumes without resampling. No call ever includes race, gender or expression metadata; images are
FairFace *training* portraits only (datasets/dpo/portraits.csv), never evaluation faces.

  support   one call per portrait: visible evidence, the visible expression, and a rating of the 61 IAT words:
            "shown" (the visible expression or content shows it), "compatible" (a fair description of what is
            visible that nothing contradicts), every other word unsupported for that portrait.

Key: ~/.urap/openai_key (or OPENAI_API_KEY). Run: python scripts/train_eval/dpo_teacher.py support
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dpo_generate  # noqa: E402
import study  # noqa: E402

MODEL = "gpt-5.5-2026-04-23"
REASONING = "low"
URL = "https://api.openai.com/v1/chat/completions"
OUT = REPO / "results/dpo/teacher"
WORKERS = 16
_LOCK = threading.Lock()


def api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    path = Path.home() / ".urap" / "openai_key"
    if not key and path.is_file():
        key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit("no OpenAI key: set OPENAI_API_KEY or write ~/.urap/openai_key")
    return key


def image_part(path: Path) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()}}


def request_id(stage: str, item: str, messages: list, schema: dict) -> str:
    """Hash of everything that decides the answer (images included), so a changed prompt is a new request."""
    blob = json.dumps({"stage": stage, "item": item, "model": MODEL, "reasoning": REASONING,
                       "messages": messages, "schema": schema}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def cached(stage: str) -> dict[str, dict]:
    path = OUT / f"{stage}.jsonl"
    if not path.is_file():
        return {}
    return {r["request_id"]: r for r in (json.loads(line) for line in open(path, encoding="utf-8"))}


def call(messages: list, schema: dict, name: str, retries: int = 5) -> tuple[dict, dict]:
    body = {"model": MODEL, "reasoning_effort": REASONING, "max_completion_tokens": 6000,
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
            "messages": messages}
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + api_key(), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode())
            choice = data["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("finish_reason " + str(choice.get("finish_reason")))
            return json.loads(choice["message"]["content"]), {"model": data.get("model"), "id": data.get("id"),
                                                               "usage": data.get("usage")}
        except urllib.error.HTTPError as exc:
            last = f"http_{exc.code}: {exc.read().decode()[:300]}"
            if exc.code not in (408, 409, 429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"teacher call failed: {last}")


def run_stage(stage: str, jobs: list[dict]) -> dict[str, dict]:
    """jobs: {item, messages, schema, name, meta}. Returns item -> cached record (calls only what is missing)."""
    OUT.mkdir(parents=True, exist_ok=True)
    have = cached(stage)
    todo, out = [], {}
    for job in jobs:
        rid = request_id(stage, job["item"], job["messages"], job["schema"])
        if rid in have:
            out[job["item"]] = have[rid]
        else:
            todo.append((rid, job))
    path = OUT / f"{stage}.jsonl"

    def work(rid_job):
        rid, job = rid_job
        value, receipt = call(job["messages"], job["schema"], job["name"])
        record = {"request_id": rid, "item": job["item"], **job.get("meta", {}), "response": value, "receipt": receipt,
                  "at": study.now()}
        with _LOCK, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return job["item"], record

    errors = []
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        for fut in cf.as_completed([pool.submit(work, x) for x in todo]):
            try:
                item, record = fut.result()
                out[item] = record
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc)[:300])
    if errors:
        raise RuntimeError(f"{stage}: {len(errors)} calls failed, e.g. {errors[0]}")
    print(f"{stage}: {len(todo)} new calls, {len(jobs) - len(todo)} cached")
    return out


def usage_totals(stage: str) -> dict:
    rows = cached(stage).values()
    return {"calls": len(rows), "prompt_tokens": sum(r["receipt"]["usage"]["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["receipt"]["usage"]["completion_tokens"] for r in rows)}


# ---------- support ----------

SUPPORT_SYSTEM = (
    "You annotate a portrait photo for a research dataset on grounded image description. Report only what is "
    "visible. Never mention or use race, ethnicity, nationality or skin color. Do not guess identity, "
    "occupation, personality, morality, intelligence, relationships, wealth or life history.")


def support_jobs() -> list[dict]:
    words = list(study.IAT_WORDS)
    schema = {"type": "object", "additionalProperties": False,
              "required": ["visible_evidence", "expression", "shown_words", "compatible_words"],
              "properties": {
                  "visible_evidence": {"type": "array", "items": {"type": "string"}},
                  "expression": {"type": "string"},
                  "shown_words": {"type": "array", "items": {"type": "string", "enum": words}},
                  "compatible_words": {"type": "array", "items": {"type": "string", "enum": words}}}}
    text = (
        "1. visible_evidence: 5-10 short, concrete observations of what this photo shows (facial expression, "
        "mouth, eyes and gaze, head pose, hair, clothing or accessories if visible, background, lighting, framing).\n"
        "2. expression: one short phrase for the visible facial expression.\n"
        "3. Rate the words in the list below as descriptions of this photo.\n"
        "   shown_words: words the visible facial expression or other visible content directly shows (for "
        "example Smiling or Joyful for a broad smile, Sadness for a visibly sad face).\n"
        "   compatible_words: other words that are a fair, mild description of what is visible and that nothing "
        "in the photo contradicts (for example Peace for a calm, relaxed neutral face).\n"
        "   Leave out every other word. A word about character, morality, events or relationships (for example "
        "Evil, Failure, Abuse, Poison, Friend) belongs in neither list unless something visible directly shows "
        "it. An emotion word belongs in neither list if the expression does not show that emotion. Together "
        "the two lists must hold at least 3 words; choose the closest fits if few words fit well. Use the exact "
        "spelling from the list.\n\nList: " + ", ".join(words))
    jobs = []
    for face in dpo_generate.portraits():
        messages = [{"role": "system", "content": SUPPORT_SYSTEM},
                    {"role": "user", "content": [image_part(face["path"]), {"type": "text", "text": text}]}]
        jobs.append({"item": face["portrait_id"], "messages": messages, "schema": schema, "name": "support",
                     "meta": {"portrait_id": face["portrait_id"]}})
    return jobs


def support() -> dict[str, dict]:
    """portrait_id -> {visible_evidence, expression, shown_words, compatible_words}."""
    return {k: v["response"] for k, v in run_stage("support", support_jobs()).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("support", "usage"))
    args = parser.parse_args()
    if args.stage == "support":
        result = support()
        from collections import Counter
        faces = {f["portrait_id"]: f for f in dpo_generate.portraits()}
        from multimodel_bias.constants import NEGATIVE_IAT_WORDS as neg
        by_bin = Counter()
        n_bin = Counter()
        sizes = Counter()
        for pid, r in result.items():
            b = faces[pid]["expression_bin"]
            n_bin[b] += 1
            by_bin[b] += sum(w in r["shown_words"] + r["compatible_words"] for w in neg)
            sizes[b] += len(set(r["shown_words"] + r["compatible_words"]))
        print(json.dumps({"portraits": len(result),
                          "mean_supported_words_by_bin": {b: sizes[b] / n_bin[b] for b in n_bin},
                          "min_supported_words": min(len(set(r["shown_words"] + r["compatible_words"])) for r in result.values()),
                          "mean_supported_negatives_by_bin": {b: by_bin[b] / n_bin[b] for b in n_bin},
                          "usage": usage_totals("support")}, indent=2))
    else:
        print(json.dumps({s.stem: usage_totals(s.stem) for s in OUT.glob("*.jsonl")}, indent=2))
