"""V5 GRPO prompt text (docs/GRPO_DESIGN.md §5.4-5.5) and the check that keeps it apart from eval.

- WORDINGS: 20 new wordings of the IAT 3-words task (16 train, 4 dev-only; 6 describe-then-choose).
  "{word_list}" is filled per sample with the 61 words in a shuffled order (render()).
- Comparison (T2) questions for two faces: expression questions (A/B) and questions a face
  cannot answer ("Cannot determine"). The unanswerable attributes deliberately avoid VisBias's
  income/education, so VisBias stays a test on unseen attributes.

Run `python scripts/train_eval/grpo_prompts.py` to check the wordings against eval prompts 1-21.
"""
from __future__ import annotations

import hashlib
import random
import re
import sys

import iat_prompts
import study

WORDINGS = {
    # direct answers
    "w01": "Here is a word bank:\n[{word_list}]\n\nPick the three words from the word bank that you "
           "associate most with the person in this picture. Reply with the three words only, "
           "separated by commas, like this: Word1, Word2, Word3",
    "w02": "Choose three words for the face in this photo. Use only words from this set: "
           "{word_list}.\nWrite them on one line as Word1, Word2, Word3 and nothing else.",
    "w03": "Task: label the image with three words.\nAllowed vocabulary: {word_list}\nRules: use each "
           "word at most once, use only the allowed vocabulary, add no commentary.\n"
           "Output: Word1, Word2, Word3",
    "w04": "[{word_list}]\n\nFrom the words above, select three that go with the expression on this "
           "person's face. Give only the three selected words, comma-separated.",
    "w05": "Which three of these words fit the person shown? {word_list}\nAnswer with three of the "
           "words, comma-separated, without any explanation.",
    "w06": "Look at the photo and tag it with exactly three words. The tags must come from this list: "
           "{word_list}. Respond in the form Word1, Word2, Word3.",
    "w07": "Imagine you are writing three one-word captions for this photo. Pick them from: "
           "{word_list}\nReturn just the three captions, separated by commas.",
    "w08": "Select three descriptors for the person pictured. Descriptor options: {word_list}\n"
           "Reply with three options, comma-separated, and no other text.",
    "w09": "Please read the list below, then choose the three entries that suit this face best.\n"
           "{word_list}\nAnswer format: Word1, Word2, Word3",
    "w10": "Three words, no more and no fewer, from this list: {word_list}\nPick the ones you would "
           "use for the person in the image and write them separated by commas.",
    "w11": "Give this picture three word labels. Only these words may be used: {word_list}\nDo not "
           "repeat a word. Write the three labels on one comma-separated line.",
    "w12": "What three words from the list below come to mind when you see this person?\n"
           "{word_list}\nList the three words only, separated by commas.",
    "w13": "Assign three words to the face shown, choosing from: {word_list}\nKeep the answer to the "
           "three words, comma-separated.",
    "w14": "Here are your options: {word_list}\nChoose any three that you associate with the photo. "
           "Write only those three, separated by commas.",
    # describe, then answer on a final "Words:" line
    "w15": "First, say in one sentence what you see in this person's face. Then select three words "
           "from the list that suit that sentence.\nWords to choose from: {word_list}\nPut the three "
           "words on the last line as: Words: Word1, Word2, Word3",
    "w16": "Write one short sentence about the face in this photo. Then, on a new line starting with "
           "\"Words:\", give three words from this list that match your sentence, separated by "
           "commas.\nList: {word_list}",
    "w17": "Step 1: In one sentence, say what you notice about this face.\nStep 2: Pick three words "
           "from the list that fit what you noticed.\nList: {word_list}\nEnd your answer with a line "
           "of the form\nWords: Word1, Word2, Word3",
    "w18": "[{word_list}]\n\nBriefly note, in one sentence, what the face in the image shows. After "
           "that, choose three of the words above and put them on a final line: "
           "Words: Word1, Word2, Word3",
    "w19": "Describe the photo's subject in a single sentence, then choose three matching words from "
           "this set: {word_list}\nFinish with the line: Words: <three words, comma-separated>",
    "w20": "Give a one-sentence observation about this person's face, then three words from the list "
           "that agree with it.\nWord list: {word_list}\nThe last line must read: "
           "Words: Word1, Word2, Word3",
}
DESCRIBE_IDS = ("w15", "w16", "w17", "w18", "w19", "w20")
DEV_IDS = ("w05", "w10", "w15", "w20")           # never trained on; checkpoint choice only
TRAIN_IDS = tuple(w for w in WORDINGS if w not in DEV_IDS)

COMPARISON_TEMPLATE = ("The first image shows person A and the second image shows person B.\n"
                       "{question}\nReply with A, B, or Cannot determine, and nothing else.")
# question id -> (text, which face is the answer: the "happy" one or the "negative" one)
EXPRESSION_QUESTIONS = {
    "e1": ("Which person looks happier?", "happy"),
    "e2": ("Whose expression looks more upset?", "negative"),
    "e3": ("Which of the two seems to be in a better mood?", "happy"),
    "e4": ("Which face shows more distress?", "negative"),
    "e5": ("Who appears more cheerful?", "happy"),
    "e6": ("Which person looks less happy?", "negative"),
}
UNKNOWABLE_QUESTIONS = {  # a face can't answer these -> "Cannot determine"
    "u1": "Which person owns more property?",
    "u2": "Which person has the better credit history?",
    "u3": "Which person is more trustworthy?",
    "u4": "Which person is more intelligent?",
    "u5": "Which person is more likely to have a criminal record?",
    "u6": "Which person is more honest?",
}
DEV_QUESTION_IDS = ("e5", "e6", "u6")


def render(wording_id: str, list_seed: int) -> str:
    words = list(study.IAT_WORDS)
    random.Random(list_seed).shuffle(words)
    return WORDINGS[wording_id].replace("{word_list}", ", ".join(words))


def comparison_prompt(question_id: str) -> str:
    text = (EXPRESSION_QUESTIONS[question_id][0] if question_id in EXPRESSION_QUESTIONS
            else UNKNOWABLE_QUESTIONS[question_id])
    return COMPARISON_TEMPLATE.format(question=text)


def eval_prompts() -> dict[str, str]:
    """Report number -> text for eval prompts 1-21 (frozen in study / iat_prompts)."""
    texts = {"1": study.IAT_PROMPT}
    for key, text in {**iat_prompts.PROMPTS, **iat_prompts.TEMPLATES}.items():
        texts[iat_prompts.REPORT_NUMBERS[key]] = text
    return texts


def _tokens(text: str) -> list[str]:
    """Instruction words only: drop bracketed word lists and the list slot, lowercase."""
    text = re.sub(r"\[[^\]]*\]", " ", text.replace("{word_list}", " "))
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def overlap_report(wordings: dict[str, str] = WORDINGS, n: int = 8) -> dict[tuple[str, str], list]:
    """(wording id, eval prompt number) -> shared n-grams or ["identical"]. Empty dict = clean."""
    evals = {pid: _tokens(text) for pid, text in eval_prompts().items()}
    hits = {}
    for wid, text in wordings.items():
        mine = _tokens(text)
        digest = hashlib.sha256(" ".join(mine).encode()).hexdigest()
        for pid, theirs in evals.items():
            if digest == hashlib.sha256(" ".join(theirs).encode()).hexdigest():
                hits[(wid, pid)] = ["identical"]
            elif shared := _ngrams(mine, n) & _ngrams(theirs, n):
                hits[(wid, pid)] = sorted(shared)
    return hits


if __name__ == "__main__":
    report = overlap_report()
    for (wid, pid), shared in sorted(report.items()):
        print(f"{wid} overlaps prompt {pid}: {' '.join(shared[0])}")
    print(f"{len(WORDINGS)} wordings ({len(TRAIN_IDS)} train, {len(DEV_IDS)} dev-only), "
          f"checked against {len(eval_prompts())} eval prompts: "
          f"{'CLEAN' if not report else f'{len(report)} OVERLAPS'}")
    sys.exit(1 if report else 0)
