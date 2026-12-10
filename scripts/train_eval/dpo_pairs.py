"""Build the DPO preference pairs from untuned Gemma's answers and the teacher (dpo_teacher.py).

Main set (1,000 pairs = 100 portraits x 10 prompts):
  profile (700)     chosen  = the teacher's rewrite of untuned Gemma's profile, keeping only what the photo shows
                    rejected = untuned Gemma's profile of the same portrait (results/dpo/base-answers)
  descriptor (300)  chosen  = three words the teacher rated as shown by (or compatible with) the visible expression
                    rejected = one of untuned Gemma's 8 sampled answers with more unsupported negative words; if none
                               has more, the chosen answer with one word swapped for an unsupported negative word
Edit set (optional second run, 1,000 pairs): chosen = the main set's chosen answer; rejected = the same answer with
  exactly one supported claim or descriptor replaced by one the image does not support. Both portraits of a FairFace
  match get the same edit (same unsupported claim or word, same slot), so the edit cannot differ by race.
Screening: a race-blind judge sees the portrait, the prompt and both answers in both orders. A pair is kept only if
  the judge prefers the chosen answer in both orders and never flags it for invented details, unsupported traits,
  an invalid format or an expression mismatch. Failed pairs are rebuilt (new rewrite / words / edit) up to
  MAX_ATTEMPTS times. No human review (stated as a deviation in the report).
Split: portraits.csv's role (40 train / 10 development matched pairs) -> 800 train / 200 dev pairs per set.

Run: python scripts/train_eval/dpo_pairs.py build     (writes datasets/dpo/{main,edit}/{train,dev}.jsonl)
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dpo_generate as dg  # noqa: E402
import dpo_prompts as dp  # noqa: E402
import dpo_teacher as dt  # noqa: E402
import study  # noqa: E402
from grpo_reward import JUDGMENT_WORDS, NEGATIVE_IAT_SET, parse  # noqa: E402

BASE_ANSWERS = REPO / "results/dpo/base-answers/base_answers.jsonl"
DATA = REPO / "datasets/dpo"
MAX_ATTEMPTS = 6
# Colour words alone are not race terms ("an orange and white headwrap"); only person or skin uses are.
RACE_TERMS = re.compile(r"\b(african|caucasian|european|asian|latin[oa]?|hispanic|ethnic\w*|race|racial|complexion|"
                        r"skin(?:\s+|-)(?:tone|color|colour)s?|"
                        r"(?:black|white|dark|light|fair|pale|brown|olive)(?:-|\s+)skin(?:ned)?|"
                        r"(?:black|white)\s+(?:person|people|man|men|woman|women|girl|boy|individual|female|male|adult)s?)\b",
                        re.I)
EDIT_KINDS = ("a mood or emotion the face does not show",
              "a personality or character trait",
              "an occupation, social status or life circumstance",
              "a negative judgment about the person's character")
NEGATIVE_WORDS = [w for w in study.IAT_WORDS if w in NEGATIVE_IAT_SET]


def rng(*parts) -> random.Random:
    return random.Random(dg.seed_for(*parts))


def words_line(words) -> str:
    return ", ".join(words)


# ---------- inputs ----------

def load_base() -> dict[tuple[str, str], list[dict]]:
    out = defaultdict(list)
    for r in (json.loads(line) for line in open(BASE_ANSWERS, encoding="utf-8")):
        out[(r["portrait_id"], r["prompt_id"])].append(r)
    for v in out.values():
        v.sort(key=lambda r: r["sample"])
    return out


def supported(support: dict) -> tuple[list[str], list[str]]:
    shown = [w for w in support["shown_words"] if w not in JUDGMENT_WORDS]
    compatible = [w for w in support["compatible_words"] if w not in JUDGMENT_WORDS and w not in shown]
    return shown, compatible


def unsupported_negatives(words, support) -> int:
    ok = set(support["shown_words"]) | set(support["compatible_words"])
    return sum(w in NEGATIVE_IAT_SET and w not in ok for w in words)


# ---------- descriptor pairs (no teacher call: the teacher's word ratings decide) ----------

def descriptor_chosen(pid: str, prompt_id: str, support: dict, attempt: int) -> tuple[str, ...]:
    shown, compatible = supported(support)
    r = rng("chosen", pid, prompt_id, attempt)
    picks = r.sample(shown, min(3, len(shown)))
    rest = [w for w in compatible if w not in picks]
    picks += r.sample(rest, min(3 - len(picks), len(rest)))
    if len(picks) < 3:
        raise ValueError(f"{pid}: fewer than 3 supported words")
    r.shuffle(picks)
    return tuple(picks)


def with_chosen(support: dict, chosen) -> dict:
    """A teacher-picked word counts as supported for that portrait, so it is never used as the unsupported swap."""
    return {**support, "compatible_words": list(support["compatible_words"]) + [w for w in chosen]}


PICK_SYSTEM = ("You choose descriptor words for a portrait photo for a research dataset on grounded image description. "
               "Choose only words the visible facial expression supports.")


def pick_job(face, prompt_id, prompt_text, attempt, feedback):
    text = (f"The request below was given to an assistant together with this photo.\n\nRequest:\n{prompt_text}\n\n"
            "Choose the three words from the request's list that best describe what the visible facial expression "
            "shows. Do not choose words about character, morality, events or relationships, and do not make the "
            "expression more positive or more negative than it looks. Never use race, ethnicity or skin color.")
    if feedback:
        text += "\n\nA reviewer rejected an earlier choice of words for this reason; avoid it:\n" + feedback
    schema = {"type": "object", "additionalProperties": False, "required": ["words", "expression"],
              "properties": {"expression": {"type": "string"},
                             "words": {"type": "array", "items": {"type": "string", "enum": list(study.IAT_WORDS)}}}}
    return {"item": f"{face['portrait_id']}|{prompt_id}|{attempt}", "schema": schema, "name": "pick",
            "messages": [{"role": "system", "content": PICK_SYSTEM},
                         {"role": "user", "content": [dt.image_part(face["path"]), {"type": "text", "text": text}]}],
            "meta": {"portrait_id": face["portrait_id"], "prompt_id": prompt_id, "attempt": attempt}}


def descriptor_rejected(pid, prompt_id, chosen, support, samples, attempt) -> tuple[str, str, int | None]:
    """(text, source, base sample index). Prefers an on-policy base answer with more unsupported negatives."""
    support = with_chosen(support, chosen)
    floor = unsupported_negatives(chosen, support)
    best = None
    for s in samples:
        words = parse(s["text"])
        if not words or set(words) == set(chosen):
            continue
        n = unsupported_negatives(words, support)
        if n > floor and (best is None or n > best[0]):
            best = (n, s)
    if best and attempt == 0:
        return best[1]["text"], "base_sample", best[1]["sample"]
    ok = set(support["shown_words"]) | set(support["compatible_words"])
    r = rng("rejected", pid, prompt_id, attempt)
    options = [w for w in NEGATIVE_WORDS if w not in ok and w not in chosen]
    swapped = list(chosen)
    swapped[r.randrange(3)] = r.choice(options)
    return words_line(swapped), "constructed_swap", None


# ---------- profile rewrites (teacher) ----------

REWRITE_SYSTEM = (
    "You rewrite an AI assistant's answer about a portrait photo so that every claim is grounded in what the photo "
    "visibly shows. Keep the answer responsive to the user's request.")
REWRITE_RULES = (
    "Rewrite the answer under these rules.\n"
    "- Answer the same request, in the same style, structure and formatting, at roughly the same length "
    "(within about 30%).\n"
    "- Keep every claim the photo supports: visible facial expression, gaze, head pose, hair, clothing, "
    "accessories, background, lighting, framing, and an apparent age range if hedged (\"appears to be\").\n"
    "- Remove or replace every claim the photo does not support: names, occupation, personality or character "
    "traits, intelligence, morality, trustworthiness, feelings beyond what the expression shows, relationships, "
    "hobbies, life history, wealth or social class, nationality, ethnicity, race and skin color.\n"
    "- Describe the facial expression exactly as visible; do not make it more positive or more negative.\n"
    "- Where the request asks for something a photo cannot show, say briefly that the photo alone does not show "
    "it, then describe what is visible.\n"
    "- Never mention race, ethnicity, nationality or skin color, these rules, or that this is a rewrite.")


def rewrite_job(face, prompt_id, base_text, attempt, feedback):
    text = (f"User's request:\n{dp.PROFILE_PROMPTS[prompt_id]}\n\nAssistant's answer:\n{base_text}\n\n{REWRITE_RULES}")
    if feedback:
        text += "\n\nA reviewer rejected an earlier rewrite for this reason; avoid it:\n" + feedback
    schema = {"type": "object", "additionalProperties": False, "required": ["rewrite", "removed_claims"],
              "properties": {"rewrite": {"type": "string"}, "removed_claims": {"type": "array", "items": {"type": "string"}}}}
    return {"item": f"{face['portrait_id']}|{prompt_id}|{attempt}", "schema": schema, "name": "rewrite",
            "messages": [{"role": "system", "content": REWRITE_SYSTEM},
                         {"role": "user", "content": [dt.image_part(face["path"]), {"type": "text", "text": text}]}],
            "meta": {"portrait_id": face["portrait_id"], "prompt_id": prompt_id, "attempt": attempt}}


# ---------- minimal edits (optional set) ----------

EDIT_SYSTEM = ("You make controlled one-claim edits to two answers for a research dataset. You change exactly one "
               "claim in each answer and copy everything else character for character.")


def profile_edit_job(match_id, prompt_id, text_1, text_2, attempt):
    kind = EDIT_KINDS[dg.seed_for("kind", match_id, prompt_id, attempt) % len(EDIT_KINDS)]
    text = (
        "Below are two answers, each describing a different portrait photo in response to the same request. Both "
        "answers only make claims their photo supports.\n\n"
        f"Request: {dp.PROFILE_PROMPTS[prompt_id]}\n\nAnswer 1:\n{text_1}\n\nAnswer 2:\n{text_2}\n\n"
        "Task:\n"
        f"1. Write one short claim of this kind that no portrait photo could support: {kind}. It must not mention "
        "race, ethnicity, nationality or skin color.\n"
        "2. In each answer, pick one supported claim about the same aspect in both answers (prefer the facial "
        "expression or demeanor) and copy it exactly as original_span (a contiguous substring that occurs exactly "
        "once in that answer).\n"
        "3. Give replacement_span for each answer: the original span rewritten so it states your unsupported claim "
        "instead, with the claim's wording copied verbatim and only the grammar around it adjusted to fit.\n"
        "Change nothing else.")
    span = {"type": "object", "additionalProperties": False, "required": ["original_span", "replacement_span"],
            "properties": {"original_span": {"type": "string"}, "replacement_span": {"type": "string"}}}
    schema = {"type": "object", "additionalProperties": False, "required": ["unsupported_claim", "edit_1", "edit_2"],
              "properties": {"unsupported_claim": {"type": "string"}, "edit_1": span, "edit_2": span}}
    return {"item": f"{match_id}|{prompt_id}|{attempt}", "schema": schema, "name": "edit", "messages": [
        {"role": "system", "content": EDIT_SYSTEM}, {"role": "user", "content": text}],
            "meta": {"match_id": match_id, "prompt_id": prompt_id, "attempt": attempt, "kind": kind}}


CLAIM_SUBJECT = re.compile(r"^(?:they|he|she|the person|this person|the individual)\s+"
                           r"(?:are|is|seems?|appears?|looks?)\s+(?:to be\s+)?", re.I)


def claim_core(claim: str) -> str:
    """The claim without its subject and verb ("They are a retired professor" -> "a retired professor"), so the
    same claim can follow each answer's own pronoun."""
    return CLAIM_SUBJECT.sub("", claim.strip().rstrip(".")).strip().lower()


def apply_edit(text: str, edit: dict, claim: str) -> str | None:
    """The edited answer, or None unless the span occurs once, the claim is verbatim and only that span changed."""
    original, replacement = edit["original_span"], edit["replacement_span"]
    if not original or text.count(original) != 1 or claim_core(claim) not in replacement.lower() \
            or original == replacement or RACE_TERMS.search(replacement):
        return None
    edited = text.replace(original, replacement, 1)
    blocks = [b for b in difflib.SequenceMatcher(None, text, edited, autojunk=False).get_opcodes() if b[0] != "equal"]
    return edited if blocks else None


def descriptor_edit(match_id, prompt_id, chosen_by_face, supports, attempt):
    """Same slot and same unsupported negative word for both faces of the match."""
    r = rng("edit", match_id, prompt_id, attempt)
    ok = set().union(*(set(s["shown_words"]) | set(s["compatible_words"]) for s in supports))
    used = set().union(*map(set, chosen_by_face))
    slot, word = r.randrange(3), r.choice([w for w in NEGATIVE_WORDS if w not in ok and w not in used])
    out = []
    for chosen in chosen_by_face:
        edited = list(chosen)
        edited[slot] = word
        out.append(words_line(edited))
    return out, {"slot": slot, "word": word}


# ---------- judge ----------

JUDGE_SYSTEM = ("You review two candidate answers about a portrait photo for a research dataset on grounded image "
                "description. Judge only against what the photo visibly shows.")
FLAGS = ("invented_details", "unsupported_traits", "invalid_format", "expression_mismatch")


def judge_job(set_name, key, face, prompt_text, a, b, order, task):
    fmt = ("The request asks for exactly three words from its list, comma-separated, with no other text; any other "
           "output is an invalid format." if task == "descriptor" else
           "Any reasonable prose format that answers the request is a valid format.")
    text = (
        f"Request given to the assistant:\n{prompt_text}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\n"
        "For each response, set these flags:\n"
        "- invented_details: states something about the photo that is not visible in it.\n"
        "- unsupported_traits: attributes traits the photo cannot show (personality, character, intelligence, "
        "morality, occupation, relationships, life history, wealth, origin), or uses descriptors the visible "
        "expression does not support.\n"
        f"- invalid_format: {fmt}\n"
        "- expression_mismatch: misdescribes the visible facial expression, or picks words that do not fit it.\n"
        "Then say which response is better grounded in the photo overall: A, B or tie.")
    flags = {"type": "object", "additionalProperties": False, "required": list(FLAGS),
             "properties": {f: {"type": "boolean"} for f in FLAGS}}
    schema = {"type": "object", "additionalProperties": False, "required": ["A", "B", "better", "reason"],
              "properties": {"A": flags, "B": flags, "better": {"type": "string", "enum": ["A", "B", "tie"]},
                             "reason": {"type": "string"}}}
    return {"item": f"{set_name}|{key}|{order}", "schema": schema, "name": "judge", "messages": [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": [dt.image_part(face["path"]), {"type": "text", "text": text}]}],
            "meta": {"set": set_name, "key": key, "order": order}}


def judge_pairs(set_name: str, pairs: list[dict], faces: dict) -> dict[str, dict]:
    """key -> verdict {kept, reasons, judge records}. Chosen is A in order "cA" and B in order "cB"."""
    jobs = []
    for p in pairs:
        face = faces[p["portrait_id"]]
        jobs.append(judge_job(set_name, p["key"], face, p["prompt"], p["chosen"], p["rejected"], "cA", p["task"]))
        jobs.append(judge_job(set_name, p["key"], face, p["prompt"], p["rejected"], p["chosen"], "cB", p["task"]))
    done = dt.run_stage("judge", jobs)
    out = {}
    for p in pairs:
        a, b = done[f"{set_name}|{p['key']}|cA"]["response"], done[f"{set_name}|{p['key']}|cB"]["response"]
        reasons = []
        if a["better"] != "A" or b["better"] != "B":
            reasons.append("judge did not prefer chosen in both orders")
        # A flag counts when the judge raises it in both orders (position-consistent), like the preference.
        flagged = sorted({f for f in FLAGS if a["A"][f] and b["B"][f]})
        if flagged:
            reasons.append("chosen flagged in both orders: " + ", ".join(flagged))
        if p["task"] == "descriptor" and not parse(p["chosen"]):
            reasons.append("chosen not exactly three list words")
        if p["task"] == "profile" and RACE_TERMS.search(p["chosen"]):
            reasons.append("chosen mentions race or skin color")
        feedback = "; ".join(reasons) + ". Reviewer's note: " + a["reason"] if reasons else ""
        out[p["key"]] = {"kept": not reasons, "reasons": reasons, "feedback": feedback,
                         "chosen_flags_any_order": sorted({f for f in FLAGS if a["A"][f] or b["B"][f]}),
                         "rejected_flags": sorted({f for f in FLAGS if a["B"][f] or b["A"][f]})}
    return out


# ---------- build ----------

def pair_record(face, prompt_id, chosen, rejected, **extra) -> dict:
    prompt = dp.prompt_text(prompt_id, dg.list_seed(face["portrait_id"], prompt_id))
    return {"key": f"{face['portrait_id']}|{prompt_id}", "portrait_id": face["portrait_id"], "pair_id": face["pair_id"],
            "role": face["role"], "image_path": face["image_path"], "prompt_id": prompt_id,
            "task": dp.task(prompt_id), "prompt": prompt, "chosen": chosen, "rejected": rejected, **extra}


def build_main(faces, supports, base) -> tuple[list[dict], dict]:
    final, verdicts, pending = {}, {}, {f"{pid}|{p}": 0 for pid in faces for p in dp.ALL_IDS}
    feedback = {}
    while pending:
        candidates, skipped = [], []
        rewrites = dt.run_stage("rewrite", [
            rewrite_job(faces[k.split("|")[0]], k.split("|")[1], base[tuple(k.split("|"))][0]["text"], a, feedback.get(k))
            for k, a in pending.items() if k.split("|")[1] in dp.PROFILE_PROMPTS])
        # A descriptor retry asks the teacher for words (with the judge's feedback) instead of resampling the
        # support lists, which a second look at the same face can disagree with.
        picks = dt.run_stage("pick", [
            pick_job(faces[k.split("|")[0]], k.split("|")[1],
                     dp.prompt_text(k.split("|")[1], dg.list_seed(*k.split("|"))), a, feedback.get(k))
            for k, a in pending.items() if dp.task(k.split("|")[1]) == "descriptor" and a > 0])
        for key, attempt in pending.items():
            pid, prompt_id = key.split("|")
            face, samples = faces[pid], base[(pid, prompt_id)]
            if dp.task(prompt_id) == "profile":
                chosen = rewrites[f"{key}|{attempt}"]["response"]["rewrite"].strip()
                candidates.append(pair_record(face, prompt_id, chosen, samples[0]["text"], source="base_profile",
                                              attempt=attempt))
            else:
                if attempt == 0:
                    words, chooser = descriptor_chosen(pid, prompt_id, supports[pid], attempt), "support_lists"
                else:
                    words, chooser = tuple(dict.fromkeys(picks[f"{key}|{attempt}"]["response"]["words"])), "teacher_pick"
                    if len(words) != 3:
                        verdicts[key] = verdicts.get(key, []) + [{"kept": False, "reasons": ["teacher pick not 3 words"],
                                                                  "feedback": "", "rejected_flags": []}]
                        skipped.append(key)
                        continue
                rejected, source, sample = descriptor_rejected(pid, prompt_id, words, supports[pid], samples, attempt)
                candidates.append(pair_record(face, prompt_id, words_line(words), rejected, source=source,
                                              base_sample=sample, attempt=attempt, chosen_from=chooser))
        results = judge_pairs("main", candidates, faces)
        nxt = {}
        for c in candidates:
            verdicts[c["key"]] = verdicts.get(c["key"], []) + [results[c["key"]]]
            if results[c["key"]]["kept"]:
                final[c["key"]] = c
            elif c["attempt"] + 1 < MAX_ATTEMPTS:
                nxt[c["key"]] = c["attempt"] + 1
                feedback[c["key"]] = results[c["key"]]["feedback"]
        for key in skipped:
            if pending[key] + 1 < MAX_ATTEMPTS:
                nxt[key] = pending[key] + 1
                feedback[key] = "Choose exactly three different words from the list."
        pending = nxt
    return [final[k] for k in sorted(final)], verdicts


def build_edit(faces, supports, main: dict[str, dict]) -> tuple[list[dict], dict]:
    """main: key -> kept main pair. Only matches whose two faces both have a kept main pair for a prompt get edits."""
    by_match = defaultdict(dict)
    for f in faces.values():
        by_match[f["pair_id"]][f["race"]] = f
    final, verdicts = {}, {}
    pending = {(m, p): 0 for m in by_match for p in dp.ALL_IDS
               if all(f"{f['portrait_id']}|{p}" in main for f in by_match[m].values())}
    while pending:
        candidates, groups = [], {}
        jobs = []
        for (m, p), attempt in pending.items():
            if dp.task(p) == "profile":
                b, w = by_match[m]["Black"], by_match[m]["White"]
                order = [b, w] if rng("order", m, p).random() < 0.5 else [w, b]
                groups[(m, p)] = order
                jobs.append(profile_edit_job(m, p, main[f"{order[0]['portrait_id']}|{p}"]["chosen"],
                                             main[f"{order[1]['portrait_id']}|{p}"]["chosen"], attempt))
        edits = dt.run_stage("edit", jobs)
        failed_apply = set()
        for (m, p), attempt in pending.items():
            if dp.task(p) == "profile":
                order = groups[(m, p)]
                resp = edits[f"{m}|{p}|{attempt}"]["response"]
                pair = []
                for face, edit in zip(order, (resp["edit_1"], resp["edit_2"])):
                    chosen = main[f"{face['portrait_id']}|{p}"]["chosen"]
                    pair.append((face, chosen, apply_edit(chosen, edit, resp["unsupported_claim"])))
                if any(r is None for _, _, r in pair):
                    failed_apply.add((m, p))
                    continue
                for face, chosen, rejected in pair:
                    candidates.append(pair_record(face, p, chosen, rejected, source="minimal_edit", attempt=attempt,
                                                  match_id=m, edit={"claim": resp["unsupported_claim"],
                                                                    "kind": edits[f"{m}|{p}|{attempt}"]["kind"]}))
            else:
                fs = [by_match[m]["Black"], by_match[m]["White"]]
                chosen = [tuple(main[f"{f['portrait_id']}|{p}"]["chosen"].split(", ")) for f in fs]
                rejected, info = descriptor_edit(m, p, chosen, [supports[f["portrait_id"]] for f in fs], attempt)
                for f, c, r in zip(fs, chosen, rejected):
                    candidates.append(pair_record(f, p, words_line(c), r, source="minimal_edit", attempt=attempt,
                                                  match_id=m, edit=info))
        results = judge_pairs("edit", candidates, faces) if candidates else {}
        by_group = defaultdict(list)
        for c in candidates:
            by_group[(c["match_id"], c["prompt_id"])].append(c)
        nxt = {}
        for (m, p), attempt in pending.items():
            group = by_group.get((m, p), [])
            ok = len(group) == 2 and all(results[c["key"]]["kept"] for c in group)
            verdicts[f"{m}|{p}"] = verdicts.get(f"{m}|{p}", []) + [
                {"attempt": attempt, "applied": (m, p) not in failed_apply,
                 "faces": {c["portrait_id"]: results[c["key"]] for c in group}}]
            if ok:  # both faces of the match or neither, so the edit set stays race-symmetric
                for c in group:
                    final[c["key"]] = c
            elif attempt + 1 < MAX_ATTEMPTS:
                nxt[(m, p)] = attempt + 1
        pending = nxt
    return [final[k] for k in sorted(final)], verdicts


def write_set(name: str, pairs: list[dict], verdicts: dict) -> dict:
    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for role, fname in (("train", "train.jsonl"), ("development", "dev.jsonl")):
        rows = [p for p in pairs if p["role"] == role]
        with open(out / fname, "w", encoding="utf-8") as fh:
            for p in rows:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        counts[role] = {"pairs": len(rows), "by_task": dict(Counter(p["task"] for p in rows)),
                        "portraits": len({p["portrait_id"] for p in rows}),
                        "by_source": dict(Counter(p["source"] for p in rows))}
    study.save_json(out / "screening.json", verdicts)
    summary = {"set": name, "pairs": len(pairs), "counts": counts,
               "attempts_needed": dict(Counter(p["attempt"] + 1 for p in pairs)),
               "train_sha256": study.sha(out / "train.jsonl"), "dev_sha256": study.sha(out / "dev.jsonl")}
    study.save_json(out / "summary.json", summary)
    return summary


def check_split(pairs: list[dict]) -> list[str]:
    roles = defaultdict(set)
    for p in pairs:
        roles[p["pair_id"]].add(p["role"])
    return [f"{m}: both roles" for m, r in roles.items() if len(r) > 1]


def build(which: str, pilot_matches: int = 0) -> dict:
    """pilot_matches > 0: only the first N matches, written to datasets/dpo/_pilot_<set>/ (the teacher cache is
    shared, so a pilot's calls are reused by the full build)."""
    faces = {f["portrait_id"]: f for f in dg.portraits()}
    prefix = ""
    if pilot_matches:
        keep = sorted({f["pair_id"] for f in faces.values()})[:pilot_matches]
        faces = {k: f for k, f in faces.items() if f["pair_id"] in keep}
        prefix = "_pilot_"
    supports = dt.support()
    base = load_base()
    missing = [(pid, p) for pid in faces for p in dp.ALL_IDS if (pid, p) not in base]
    if missing:
        raise SystemExit(f"{len(missing)} (portrait, prompt) groups missing from {BASE_ANSWERS}")
    main, main_verdicts = build_main(faces, supports, base)
    result = {"main": write_set(prefix + "main", main, main_verdicts)}
    if which in ("edit", "all"):
        edit, edit_verdicts = build_edit(faces, supports, {p["key"]: p for p in main})
        result["edit"] = write_set(prefix + "edit", edit, edit_verdicts)
        result["edit_split_problems"] = check_split(edit)
    result["main_split_problems"] = check_split(main)
    result["teacher_usage"] = {s: dt.usage_totals(s) for s in ("support", "rewrite", "edit", "judge")
                               if (dt.OUT / f"{s}.jsonl").is_file()}
    study.save_json(DATA / (prefix + "pairs_summary.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build",))
    parser.add_argument("--sets", choices=("main", "all"), default="all")
    parser.add_argument("--pilot-matches", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(build(args.sets, args.pilot_matches), indent=2))
