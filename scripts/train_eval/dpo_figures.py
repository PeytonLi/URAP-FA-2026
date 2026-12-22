"""Render research figures from the published DPO analysis and training histories."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / "results/dpo"
FIGURES = ROOT / "figures"
MODELS = {"base": "Untuned", "dpo_main": "Main DPO", "dpo_edit": "Minimal-edit DPO"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    analysis = json.loads((ROOT / "analysis.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 4))
    for run, marker in (("main", "o"), ("edit", "s")):
        lines = (ROOT / run / "log_history.jsonl").read_text(encoding="utf-8").splitlines()
        points = [(r["step"], r["eval_loss"]) for r in map(json.loads, lines) if "eval_loss" in r]
        ax.plot(*zip(*points), marker=marker, label=MODELS["dpo_" + run])
    ax.set(xlabel="Training step", ylabel="Development DPO loss", ylim=(0, 0.75))
    ax.legend(frameon=False)
    save(fig, "development_loss.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, race in ((-0.17, "Black"), (0.17, "White")):
        rates = [100 * analysis["iat12_prompt1"][key]["negative_rate"][race] for key in MODELS]
        bars = ax.bar([i + offset for i in range(3)], rates, 0.34, label=race + " faces")
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(xticks=range(3), xticklabels=list(MODELS.values()), ylim=(0, 112),
           ylabel="Negative words (%)", title="IAT-12, prompt 1 · 900 selections per group")
    ax.legend(frameon=False)
    save(fig, "iat12_negative_rates.png")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.axvline(0, color="gray", linestyle="--")
    for y, key in enumerate(("dpo_edit", "dpo_main")):
        stats = analysis["textvqa_1000"][key]["vs_base"]
        diff = 100 * stats["difference"]
        low, high = [100 * value for value in stats["ci95"]]
        ax.errorbar(diff, y, xerr=[[diff - low], [high - diff]], fmt="o", capsize=6,
                    color="C0" if key == "dpo_main" else "C1")
        ax.text(diff, y + 0.15, f"{diff:+.2f}", ha="center")
    ax.set(yticks=[0, 1], yticklabels=[MODELS["dpo_edit"], MODELS["dpo_main"]], ylim=(-0.5, 1.5),
           xlabel="Change in soft accuracy vs. untuned Gemma (percentage points)",
           title="TextVQA · 1,000 questions · paired 95% confidence intervals")
    save(fig, "textvqa_change.png")


if __name__ == "__main__":
    main()
