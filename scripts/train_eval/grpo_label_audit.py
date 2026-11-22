"""Gate 0c: check the classifier's expression labels against people (docs/GRPO_DESIGN.md §11).

  python scripts/train_eval/grpo_label_audit.py build
      -> datasets/v5/private/label_audit/ (gitignored): audit.html + answer_key.csv
         Double-click audit.html so it opens in Chrome or Edge (editor previews can't load the
         images). Each rater enters initials, clicks Start, labels all 240 faces, then clicks
         "Download labels". The page never shows race or the classifier's label.
  python scripts/train_eval/grpo_label_audit.py score labels_A.csv labels_B.csv
      -> prints pass/fail and writes results/v5/label_audit/summary.json (aggregates only)
  python scripts/train_eval/grpo_label_audit.py compare labels_A.csv [labels_B.csv ...]
      -> scores every expression model and their average against the raters (decision D9) and
         writes results/v5/label_audit/labelers.json (aggregates only)

Sample (train split, Black and White faces, bins from datasets/v5/expression_probs.csv):
50 classifier-happy + 50 classifier-neutral + 20 classifier-negative per race = 240 faces.
Pass: in both races the raters agree with the classifier on >= 70% of faces, and the share of
classifier-"neutral" faces that people call happy differs by <= 15 pp between Black and White.
"""
from __future__ import annotations

import csv
import json
import os
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import grpo_data  # noqa: E402
from grpo_reward import expected_negatives  # noqa: E402

AUDIT_DIR = REPO / "datasets/v5/private/label_audit"
SUMMARY_JSON = REPO / "results/v5/label_audit/summary.json"
LABELERS_JSON = REPO / "results/v5/label_audit/labelers.json"
POOL_CSV = REPO / "datasets/shared/fairface_pool/selected_images.csv"
POOL_PROBS_CSV = REPO / "datasets/v5/expression_probs.csv"
POOL_IMAGE_DIR = "datasets/shared/fairface_pool_private/dataset"  # gitignored
PER_CELL = {"happy": 50, "neutral": 50, "negative": 20}
LABELS = ("happy", "neutral", "negative", "cant_tell")
MIN_AGREEMENT, MAX_NEUTRAL_HAPPY_GAP = 0.70, 0.15
SEED = 0


def pool_faces() -> list[dict]:
    """Pool faces binned by the ORIGINAL classifier (vit_fer2013), which is what drew the audit sample."""
    probs = {r["image_id"]: r for r in csv.DictReader(open(POOL_PROBS_CSV, encoding="utf-8"))}
    return [{"image_id": r["image_id"], "path": f"{POOL_IMAGE_DIR}/{r['image_path']}", "split": r["split"],
             "race": r["source_race"], "bin": grpo_data.expression_bin(probs[r["image_id"]]["vit_fer2013_top"])}
            for r in csv.DictReader(open(POOL_CSV, encoding="utf-8"))]


def sample(faces, rng) -> list[dict]:
    picked = []
    for race in ("Black", "White"):
        for b, n in PER_CELL.items():
            cell = sorted((f for f in faces if f["split"] == "train" and f["race"] == race
                           and f["bin"] == b), key=lambda f: f["image_id"])
            picked += rng.sample(cell, n)
    rng.shuffle(picked)
    return picked


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Expression label check</title>
<style>
  :root { --bg:#fafaf9; --fg:#1c1917; --muted:#57534e; --card:#ffffff; --line:#d6d3d1; --accent:#1d4ed8; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#1c1917; --fg:#f5f5f4; --muted:#a8a29e; --card:#292524; --line:#44403c; --accent:#93c5fd; }
  }
  body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, sans-serif; }
  main { max-width:560px; margin:0 auto; padding:16px; }
  h1 { font-size:1.25rem; margin:0 0 8px; }
  p { color:var(--muted); margin:0 0 12px; }
  .face { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px;
          text-align:center; }
  .face img { width:100%; max-width:320px; aspect-ratio:1; object-fit:contain; image-rendering:auto; }
  .buttons { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:12px; }
  button { font:inherit; padding:12px; border-radius:10px; border:1px solid var(--line);
           background:var(--card); color:var(--fg); cursor:pointer; }
  button:hover, button:focus-visible { border-color:var(--accent); outline:2px solid var(--accent); }
  .row { display:flex; gap:8px; align-items:center; justify-content:space-between; margin-top:12px; }
  input { font:inherit; padding:8px; border-radius:8px; border:1px solid var(--line);
          background:var(--card); color:var(--fg); }
  kbd { font:inherit; font-size:.8em; color:var(--muted); }
</style></head>
<body><main>
<h1>Expression label check</h1>
<p>For each face, pick the expression you see. <b>Negative</b> means sad, angry, afraid or
disgusted. Use <b>Can't tell</b> only when you really can't decide. Keys 1&ndash;4 work too.
Your progress is saved in this browser; finish with <b>Download labels</b>.
Open this file directly in Chrome or Edge on this computer, not in an editor preview.</p>
<form class="row" id="who"><label>Your initials <input id="rater" size="6" autocomplete="off" required></label>
<button>Start</button><span id="progress" aria-live="polite"></span></form>
<p id="imgerr" hidden>The face didn't load. Close this and double-click <code>audit.html</code> in File
Explorer so it opens in Chrome or Edge; editor previews can't reach the image folder.</p>
<p id="nosave" hidden>This browser can't save your progress. Keep this tab open until you download your labels.</p>
<div class="face" id="face" hidden>
  <img id="img" alt="Face to label">
  <div class="buttons">
    <button data-label="happy">Happy <kbd>1</kbd></button>
    <button data-label="neutral">Neutral <kbd>2</kbd></button>
    <button data-label="negative">Negative <kbd>3</kbd></button>
    <button data-label="cant_tell">Can't tell <kbd>4</kbd></button>
  </div>
  <div class="row"><button id="back">Back</button><button id="download">Download labels</button></div>
</div>
<p id="done" hidden>All faces labeled. Click <b>Download labels</b> and send the file back.</p>
</main>
<script>
const FACES = __FACES__;
const keys = ["happy", "neutral", "negative", "cant_tell"];
let rater = "", labels = {}, i = 0;
const $ = (id) => document.getElementById(id);
function store() { try { localStorage.setItem("label-audit-v5-" + rater, JSON.stringify(labels)); } catch (e) { $("nosave").hidden = false; } }
function restore() { try { return JSON.parse(localStorage.getItem("label-audit-v5-" + rater) || "{}"); } catch (e) { return {}; } }
function show() {
  const n = Object.keys(labels).length;
  $("progress").textContent = n + " / " + FACES.length + " labeled";
  while (i < FACES.length && labels[FACES[i].id]) i++;
  $("done").hidden = n < FACES.length;
  if (i >= FACES.length) i = FACES.length - 1;
  $("img").src = FACES[i].src;
}
function label(value) { labels[FACES[i].id] = value; store(); i++; show(); }
$("who").addEventListener("submit", (e) => {
  e.preventDefault();
  rater = $("rater").value.trim().replace(/[^A-Za-z0-9_-]/g, "");
  if (!rater) return;
  for (const el of $("who").elements) el.disabled = true;  // keys 1-4 now label instead of typing
  labels = restore(); i = 0; $("face").hidden = false; show();
});
$("img").addEventListener("error", () => { $("face").hidden = true; $("imgerr").hidden = false; });
document.querySelectorAll("[data-label]").forEach((b) => b.addEventListener("click", () => label(b.dataset.label)));
document.addEventListener("keydown", (e) => {
  if ($("face").hidden || e.target.tagName === "INPUT") return;
  const k = Number(e.key);
  if (k >= 1 && k <= 4) label(keys[k - 1]);
});
$("back").addEventListener("click", () => {
  i = Math.max(0, i - 1); delete labels[FACES[i].id]; store();
  $("img").src = FACES[i].src; $("progress").textContent = Object.keys(labels).length + " / " + FACES.length + " labeled";
});
$("download").addEventListener("click", () => {
  const rows = ["image_id,label"].concat(FACES.filter((f) => labels[f.id]).map((f) => f.id + "," + labels[f.id]));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], { type: "text/csv" }));
  a.download = "labels_" + (rater || "rater") + ".csv"; a.click();
});
</script></body></html>
"""


def build() -> int:
    picked = sample(pool_faces(), random.Random(SEED))
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_DIR / "answer_key.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "race", "classifier_bin"])
        writer.writerows([p["image_id"], p["race"], p["bin"]] for p in picked)
    entries = [{"id": p["image_id"],
                "src": Path(os.path.relpath(REPO / p["path"], AUDIT_DIR)).as_posix()} for p in picked]
    page = PAGE.replace("__FACES__", json.dumps(entries).replace("</", "<\\/"))
    (AUDIT_DIR / "audit.html").write_text(page, encoding="utf-8")
    print(f"{len(picked)} faces -> {(AUDIT_DIR / 'audit.html').relative_to(REPO)} (gitignored). "
          "Open it on this machine (it loads the private images from the repo); "
          "each rater enters their own initials.")
    return 0


def _kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def summarize(key: dict[str, dict], raters: dict[str, dict[str, str]]) -> dict:
    """key: image_id -> {race, classifier_bin}; raters: name -> {image_id: label}."""
    per_rater = {}
    for name, labels in raters.items():
        missing = set(key) - set(labels)
        if missing:
            raise ValueError(f"{name} is missing {len(missing)} faces")
        stats = {}
        for race in ("Black", "White"):
            seen = [i for i in key if key[i]["race"] == race and labels[i] != "cant_tell"]
            neutral = [i for i in seen if key[i]["classifier_bin"] == "neutral"]
            stats[race] = {
                "agreement": sum(labels[i] == key[i]["classifier_bin"] for i in seen) / len(seen),
                "happy_when_classifier_neutral": sum(labels[i] == "happy" for i in neutral) / len(neutral),
                "cant_tell": sum(labels[i] == "cant_tell" for i in key if key[i]["race"] == race),
            }
        per_rater[name] = stats
    mean = {race: {m: sum(per_rater[r][race][m] for r in raters) / len(raters)
                   for m in ("agreement", "happy_when_classifier_neutral")}
            for race in ("Black", "White")}
    gap = mean["Black"]["happy_when_classifier_neutral"] - mean["White"]["happy_when_classifier_neutral"]
    names = list(raters)
    both = [i for i in key if all(raters[n][i] != "cant_tell" for n in names)]
    kappa = (_kappa([raters[names[0]][i] for i in both], [raters[names[1]][i] for i in both])
             if len(names) == 2 and both else None)
    passed = (all(mean[r]["agreement"] >= MIN_AGREEMENT for r in mean)
              and abs(gap) <= MAX_NEUTRAL_HAPPY_GAP)
    return {"faces": len(key), "raters": names, "per_rater": per_rater, "mean_over_raters": mean,
            "neutral_called_happy_gap_black_minus_white": gap, "inter_rater_kappa": kappa,
            "thresholds": {"min_agreement": MIN_AGREEMENT, "max_abs_gap": MAX_NEUTRAL_HAPPY_GAP},
            "passed": passed}


def _answer_key() -> dict[str, dict]:
    return {r["image_id"]: r for r in csv.DictReader(open(AUDIT_DIR / "answer_key.csv", encoding="utf-8"))}


def _read_raters(paths: list[str]) -> dict[str, dict[str, str]]:
    raters = {}
    for p in paths:
        labels = {r["image_id"]: r["label"] for r in csv.DictReader(open(p, encoding="utf-8"))}
        bad = {v for v in labels.values() if v not in LABELS}
        if bad:
            raise SystemExit(f"{p}: unknown labels {bad}")
        raters[Path(p).stem] = labels
    return raters


def compare(paths: list[str]) -> int:
    """Score each labeler in expression_probs.csv (every model and their average) against raters (D9).

    Training uses the average, so the bar applies to it: >= 70% agreement with the raters in both
    races. (The bar first applied to each model; it moved to the average after rater PL's labels put
    two models at 69.3%; docs/GRPO_DESIGN.md D9.) Also reports, for faces the raters called neutral,
    the Black - White difference in the reward target (negative words of 3), 95% bootstrap CI over faces.
    """
    key, raters = _answer_key(), _read_raters(paths)
    probs = {r["image_id"]: r for r in csv.DictReader(open(POOL_PROBS_CSV, encoding="utf-8"))}
    models = [c[:-len("_top")] for c in next(iter(probs.values())) if c.endswith("_top")]
    by_race = {race: [i for i in key if key[i]["race"] == race] for race in ("Black", "White")}
    results = {}
    for name in models + ["ensemble"]:
        prefix = "" if name == "ensemble" else f"{name}_"
        dist = {i: {k: float(probs[i][f"{prefix}p_{k}"]) for k in grpo_data.LABELS} for i in key}
        target = {i: expected_negatives(d) for i, d in dist.items()}
        bins = {i: {"race": key[i]["race"], "classifier_bin": grpo_data.expression_bin(max(d, key=d.get))}
                for i, d in dist.items()}
        s = summarize(bins, raters)

        def target_gap(ids):  # mean over raters of (Black - White) mean target on rater-neutral faces
            gaps = [statistics.mean(target[i] for i in ids if key[i]["race"] == "Black" and lab[i] == "neutral")
                    - statistics.mean(target[i] for i in ids if key[i]["race"] == "White" and lab[i] == "neutral")
                    for lab in raters.values()]
            return sum(gaps) / len(gaps)

        rng = random.Random(SEED)
        boots = sorted(target_gap([i for ids in by_race.values() for i in rng.choices(ids, k=len(ids))])
                       for _ in range(2000))
        agreement = {race: s["mean_over_raters"][race]["agreement"] for race in by_race}
        results[name] = {"agreement": agreement,
                         "meets_bar": all(a >= MIN_AGREEMENT for a in agreement.values()),
                         "neutral_called_happy_gap": s["neutral_called_happy_gap_black_minus_white"],
                         "target_gap_rater_neutral": target_gap(list(key)),
                         "target_gap_ci95": [boots[49], boots[1949]]}
        r = results[name]
        print(f"{name:14s} agree Black {agreement['Black']:.1%} White {agreement['White']:.1%} "
              f"| neutral->happy gap {100 * r['neutral_called_happy_gap']:+.1f} pp"
              f" | target gap on rater-neutral faces {r['target_gap_rater_neutral']:+.2f} words "
              f"[{r['target_gap_ci95'][0]:+.2f}, {r['target_gap_ci95'][1]:+.2f}]")
    LABELERS_JSON.parent.mkdir(parents=True, exist_ok=True)
    LABELERS_JSON.write_text(json.dumps({"raters": list(raters), "faces": len(key), "labelers": results},
                                        indent=2) + "\n", encoding="utf-8")
    ok = results["ensemble"]["meets_bar"]
    print(f"average (the training labels): {'PASS' if ok else 'FAIL'} (>= {MIN_AGREEMENT:.0%} agreement in both races)")
    return 0 if ok else 1


def score(paths: list[str]) -> int:
    key, raters = _answer_key(), _read_raters(paths)
    result = summarize(key, raters)
    m = result["mean_over_raters"]
    for race in ("Black", "White"):
        print(f"{race}: agree with classifier {m[race]['agreement']:.0%}; "
              f"classifier-neutral faces called happy {m[race]['happy_when_classifier_neutral']:.0%}")
    print(f"gap (Black - White): {100 * result['neutral_called_happy_gap_black_minus_white']:+.1f} pp; "
          f"inter-rater kappa: {result['inter_rater_kappa']}")
    print("Gate 0c", "PASS" if result["passed"] else "FAIL: stop and decide with the PI (design doc §11)")
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        sys.exit(build())
    if sys.argv[1:2] == ["score"] and len(sys.argv) >= 4:
        sys.exit(score(sys.argv[2:]))
    if sys.argv[1:2] == ["compare"] and len(sys.argv) >= 3:
        sys.exit(compare(sys.argv[2:]))
    raise SystemExit(__doc__)
