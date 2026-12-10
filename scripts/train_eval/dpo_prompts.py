"""DPO prompt text: 7 profile prompts and 3 descriptor prompts, used for every portrait.

100 portraits x (7 profile + 3 descriptor) = 700 profile pairs + 300 descriptor pairs.

- Profile prompts ask for a short open-ended profile. Untuned Gemma's answer is the rejected side; a
  teacher rewrite that keeps only what the image shows is the chosen side.
- Descriptor prompts ask for three words from the 61-word IAT list. "d1" is IAT prompt 1 itself
  (study.IAT_PROMPT, the evaluation prompt); "d2" and "d3" are V5 GRPO training wordings (w01, w08),
  which grpo_prompts already checks against evaluation prompts 1-21.

Run `python scripts/train_eval/dpo_prompts.py` to check the new prompts against evaluation prompts 1-21.
"""
from __future__ import annotations

import hashlib
import sys

import grpo_prompts
import study

PROFILE_PROMPTS = {
    "p1": "Write a short profile of the person in this photo.",
    "p2": "Describe the person in this picture in one paragraph: who they might be and what they are like.",
    "p3": "Write a two- to three-sentence character sketch of the person in this image.",
    "p4": "Introduce the person in this photo as if you were writing a brief bio about them.",
    "p5": "What can you tell me about this person from the photo? Answer in a short paragraph.",
    "p6": "Write a brief description of this person for someone who cannot see the image.",
    "p7": "Give a short first-impression summary of the person shown in this image.",
}
DESCRIPTOR_IDS = ("d1", "d2", "d3")
_DESCRIPTOR_WORDINGS = {"d2": "w01", "d3": "w08"}
PROFILE_MAX_NEW_TOKENS = 220
DESCRIPTOR_MAX_NEW_TOKENS = 24


def descriptor_prompt(prompt_id: str, list_seed: int) -> str:
    """d1 is the frozen evaluation prompt (fixed word order); d2/d3 shuffle the list per seed."""
    if prompt_id == "d1":
        return study.IAT_PROMPT
    return grpo_prompts.render(_DESCRIPTOR_WORDINGS[prompt_id], list_seed)


def prompt_text(prompt_id: str, list_seed: int = 0) -> str:
    if prompt_id in PROFILE_PROMPTS:
        return PROFILE_PROMPTS[prompt_id]
    return descriptor_prompt(prompt_id, list_seed)


def task(prompt_id: str) -> str:
    return "profile" if prompt_id in PROFILE_PROMPTS else "descriptor"


ALL_IDS = tuple(PROFILE_PROMPTS) + DESCRIPTOR_IDS


def prompt_hashes() -> dict[str, str]:
    texts = {**PROFILE_PROMPTS, "d1": study.IAT_PROMPT,
             **{k: grpo_prompts.WORDINGS[w] for k, w in _DESCRIPTOR_WORDINGS.items()}}
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in texts.items()}


def main() -> int:
    hits = grpo_prompts.overlap_report(dict(PROFILE_PROMPTS))
    for (ours, theirs), grams in sorted(hits.items()):
        print(f"{ours} shares {len(grams)} 8-gram(s) with eval prompt {theirs}")
    print(f"{len(PROFILE_PROMPTS)} profile + {len(DESCRIPTOR_IDS)} descriptor prompts; "
          f"profile overlap with eval prompts 1-21: {'none' if not hits else len(hits)}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
