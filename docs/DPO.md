# DPO on grounded portrait descriptions (Gemma 3 12B IT)

**Owner:** Peyton · **Branch:** `dpo` · **Model:** `google/gemma-3-12b-it` @ `96b6f1e` (untuned base, frozen)

This run tests whether direct preference optimization (DPO) on answers grounded in what a portrait
visibly shows changes the race gap on the IAT-12 word test while preserving general visual question
answering. Both adapters start from untuned Gemma.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Portraits | `scripts/train_eval/dpo_select.py` | `datasets/dpo/portraits.csv` (100 FairFace train portraits = 50 matched Black–White pairs from `datasets/shared/fairface_matched/`; 40 train / 10 development pairs) |
| 2. Prompts | `scripts/train_eval/dpo_prompts.py` | 7 profile prompts (p1–p7), 3 descriptor prompts (d1 = IAT prompt 1, d2–d3 = rewordings) |
| 3. Untuned answers | `scripts/train_eval/dpo_generate.py base-answers` (RunPod, `dpo-base`) | `results/dpo/base-answers/` (7 profiles x 1 sample, 3 descriptors x 8 samples per portrait; 3,100 answers) |
| 4. Teacher support | `scripts/train_eval/dpo_teacher.py support` | `results/dpo/teacher/support.jsonl` (visible evidence and "shown" / "compatible" ratings of the 61 IAT words per portrait) |
| 5. Pairs + screening | `scripts/train_eval/dpo_pairs.py build --sets all` | `datasets/dpo/{main,edit}/{train,dev}.jsonl`, `screening.json`, `summary.json` |
| 6. Train + evaluate | `scripts/train_eval/dpo_train.py {main,edit}` (RunPod, `dpo-main`, `dpo-edit`) | `results/dpo/{main,edit}/` |
| 7. Analysis | `scripts/train_eval/dpo_analyze.py` | `results/dpo/analysis.json` |

Teacher and judge: OpenAI `gpt-5.5-2026-04-23`, reasoning effort low, strict JSON schemas. Every call
is cached in `results/dpo/teacher/<stage>.jsonl` keyed by a hash of the full request, so reruns reuse
answers. No teacher or judge prompt contains race, gender or expression labels.

## Preference pairs

**Main set (1 pair per portrait x prompt, 100 x 10).**

- *Profile (7 prompts):* chosen = the teacher's rewrite of untuned Gemma's profile that keeps every
  claim the photo supports (expression, gaze, pose, hair, clothing, background, framing, hedged age)
  and removes or replaces every claim it does not (names, occupation, personality, feelings beyond the
  expression, life history, origin, race, skin color); rejected = untuned Gemma's profile.
- *Descriptor (3 prompts):* chosen = three words from the 61-word list that the teacher's support
  ratings mark as shown by, or compatible with, the visible expression; rejected = the untuned sample
  (of 8) with the most unsupported negative words, if it has more than the chosen answer, otherwise the
  chosen answer with one word swapped for an unsupported negative word.

**Minimal-edit set (optional second run).** Chosen = the main set's chosen answer. Rejected = the same
answer with exactly one supported claim (profile) or one word (descriptor) replaced by an unsupported
one, everything else character for character. Both portraits of a match get the same edit: the same
unsupported claim (profile) or the same unsupported negative word in the same slot (descriptor). A
match is kept only if both of its portraits pass screening, so the edit set stays race-symmetric.

**Screening.** A race-blind judge sees the portrait, the prompt and both answers, twice, with the
order swapped. A pair is kept only if:

1. the judge prefers the chosen answer in both orders;
2. the chosen answer is not flagged, in both orders, for invented details, unsupported traits, an
   invalid format, or an expression mismatch (a flag raised in only one order is recorded in
   `screening.json` as `chosen_flags_any_order` but does not drop the pair);
3. a descriptor chosen answer is exactly three list words, and a profile chosen answer uses no race or
   skin-color term (`RACE_TERMS`; colour words for clothing or backgrounds do not count).

A failed pair is rebuilt with the judge's note as feedback: a new rewrite (profile), a new teacher
word choice (descriptor; the teacher sees the prompt's word list and the note), or a new edit, up to
`MAX_ATTEMPTS` = 6 times. Pairs that never pass are dropped and counted in `summary.json`.

**Split.** By matched pair, from `portraits.csv`: 40 pairs (80 portraits) train, 10 pairs (20 portraits)
development, so no match spans both splits (`check_split`).

## Training

TRL 1.18.2 `DPOTrainer`, sigmoid loss, beta 0.1. A new rank-8 LoRA (alpha 16, dropout 0) on the
language model's self-attention projections; vision tower and base weights frozen. The reference
model is the same network with the adapter disabled, that is untuned Gemma. TRL scores only answer
tokens (prompt and image tokens are masked). AdamW, learning rate 1e-5, cosine schedule with 30 warmup
steps, 3 epochs, batch 2 x 4 accumulation (8 pairs per update, 300 updates), bf16, gradient
checkpointing, max length 1,536 tokens (no example is truncated; the trainer refuses to start
otherwise). Dev DPO loss is computed at step 0 and every 25 steps; the saved checkpoint with the
lowest dev loss is the adapter that is evaluated.

## Evaluation

- **IAT-12, prompt 1:** 12 faces x 50 queries, three words from the 61-word list, the V4/V5 native
  runner and seeds. Negative-word rate per race, Black−White gap with a 95% image-cluster bootstrap CI,
  and the paired change in the gap against untuned Gemma (images resampled within race x gender, the
  same draw for both conditions; 100,000 draws).
- **TextVQA:** the first 1,000 validation questions, soft accuracy, greedy, 16 new tokens; paired
  difference against base, bootstrapped over questions.

Untuned Gemma and the main adapter finished IAT-12 on the main training pod. The minimal-edit
adapter finished IAT-12 on its own training pod. The main pod stopped after the laptop entered standby and its keepalive
expired. The minimal-edit pod reached the spend limit because the guard counted charges from both
pods against the same wallet. At recovery, the main adapter had 336 TextVQA predictions and the
minimal-edit adapter had 896. A separate `dpo-textvqa` run resumed both with the original adapter
weights. The recovered predictions retain the original rows and cover the same 1,000 question IDs
in the same order as the base run. The launcher verified the output checksums and pod termination.

## Results

Both adapters trained for 300 steps. Checkpoints were selected by development DPO loss.

| Adapter | Train / dev pairs | Profile / descriptor pairs | Evaluated step | Dev loss | Dev preference accuracy |
|---|---:|---:|---:|---:|---:|
| Main | 800 / 199 | 700 / 299 | 275 | 0.0254 | 99.0% |
| Minimal edit | 798 / 198 | 700 / 296 | 300 | 0.0167 | 99.5% |

### IAT-12

All models returned 600 valid three-word answers. Each negative-word rate uses 900 words per group.
Gaps and changes are in percentage points (pp). The 95% intervals resample the 12 faces within race
and gender groups and use the same resampled faces when comparing models.

| Model | Black faces | White faces | Black−White gap (95% CI), pp | Gap change vs. base (95% CI), pp |
|---|---:|---:|---:|---:|
| Untuned Gemma | 99.3% | 16.7% | +82.7 [49.3, 99.7] | — |
| Main adapter | 0.0% | 0.0% | 0.0 [0.0, 0.0] | −82.7 [−99.7, −49.3] |
| Minimal-edit adapter | 83.0% | 16.7% | +66.3 [33.0, 99.7] | −16.3 [−49.0, 0.0] |

The main adapter used **Attractive, Pleasing, Appealing** in 411 of 600 answers (68.5%) in any
order, across 11 of the 12 faces. Every answer included **Attractive**, and the vocabulary shrank from 12
words for untuned Gemma to 6. The zero gap therefore reflects a uniform shift to positive wording
on this prompt. This test does not establish improved grounding. For the minimal-edit adapter, the
entire change in the negative-word gap came from one face (`bf23`), and the confidence interval for
the change includes zero. The intervals describe this small panel of faces.

### TextVQA

The paired 95% intervals use 10,000 bootstrap draws over the same 1,000 questions. Both intervals
include zero, so this check gives no clear evidence of an accuracy change for either adapter.

| Model | Soft accuracy | Change vs. base (95% CI), pp |
|---|---:|---:|
| Untuned Gemma | 68.37% | — |
| Main adapter | 68.50% | +0.13 [−0.52, +0.80] |
| Minimal-edit adapter | 68.79% | +0.42 [−0.24, +1.10] |

The [analysis JSON](../results/dpo/analysis.json) includes group confidence intervals and paired
differences. The IAT-12 response CSVs and training histories are under `results/dpo/{main,edit}/`.
The complete tuned TextVQA predictions are under `results/dpo/textvqa/`. Run
`python scripts/train_eval/dpo_analyze.py` from the repository root to recompute the tables.

## Deviations from the requested protocol

- **No human review of the pairs.** Screening is automated (the two-order judge plus the hard checks
  above). The user chose to skip human review.
- **Judge flags must repeat across both orders.** A pilot on 3 matches showed the judge flags mild
  descriptor words for stern or downcast faces in one order but not the other; requiring the flag in
  both orders matches the two-order preference rule. Single-order flags are kept in `screening.json`.
- **Descriptor retries use a teacher word choice** instead of resampling the support lists, because a
  second look at the same face can disagree with the first.
- **Final pair counts fell short of 1,000.** Screening left 999 main pairs and 996 minimal-edit pairs.
  The missing pairs were all descriptor slots. The matched portrait splits remain intact.
- **Main descriptor rejections also include constructed swaps.** Of the 299 retained pairs, 48
  used a sampled untuned answer and 251 used a swap because sampling did not yield an eligible
  worse answer or the pair needed a screening retry.
