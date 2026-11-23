"""V5 as one LoRA adapter (docs/GRPO_DESIGN.md §10, Gate 5): V4's adapter and the GRPO LoRA stacked into a single
rank-16 adapter, so the evaluation tools (base model + one PeftModel adapter) run V5 the way they ran V4.

V5 was trained as merged V4 + a new LoRA (§7.1). Both are rank 8, alpha 16 LoRAs on the same 192 language-attention
modules, so their sum is exactly one rank-16 LoRA with alpha 32 (alpha / r stays 2):
    B A = [B_V4  B_V5] [A_V4 ; A_V5] = B_V4 A_V4 + B_V5 A_V5
It runs unmerged, as V4's own evaluations did (Gate 1 / D11: merged and unmerged V4 differ only at bf16 near-ties).

Usage: python scripts/train_eval/grpo_combine.py <V5 checkpoint dir> <output dir>
The output is model weights: write it under a gitignored data/private folder, never into git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def combine(v4: dict, v5: dict, v4_config: dict, v5_config: dict) -> tuple[dict, dict, float]:
    """Tensors and config of the stacked adapter, and the worst relative error of B A against the sum."""
    import torch
    for cfg in (v4_config, v5_config):
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_dora") or cfg.get("use_rslora"):
            raise ValueError("only plain LoRA with one rank and alpha can be stacked")
    if v4_config["lora_alpha"] / v4_config["r"] != v5_config["lora_alpha"] / v5_config["r"]:
        raise ValueError("the two adapters scale differently (alpha / r)")
    if set(v4) != set(v5):
        raise ValueError("the adapters cover different modules")
    out, worst = {}, 0.0
    for key in sorted(k for k in v4 if k.endswith("lora_A.weight")):
        b_key = key.replace("lora_A", "lora_B")
        a = torch.cat([v4[key], v5[key]], 0)
        b = torch.cat([v4[b_key], v5[b_key]], 1)
        want = v4[b_key].double() @ v4[key].double() + v5[b_key].double() @ v5[key].double()
        err = ((b.double() @ a.double()) - want).abs().max().item() / max(want.abs().max().item(), 1e-30)
        worst = max(worst, err)
        out[key], out[b_key] = a.contiguous(), b.contiguous()
    config = {**v5_config, "r": v4_config["r"] + v5_config["r"],
              "lora_alpha": v4_config["lora_alpha"] + v5_config["lora_alpha"]}
    return out, config, worst


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(v5_dir: Path, out_dir: Path) -> dict:
    from safetensors.torch import load_file, save_file

    import textvqa_eval as tv
    v4_dir = Path(tv.resolve_adapter(None, tv.V4_HUB_REPO, tv.V4_HUB_REVISION))  # pinned, sha-checked
    read = lambda d: (load_file(str(d / "adapter_model.safetensors")),  # noqa: E731
                      json.loads((d / "adapter_config.json").read_text(encoding="utf-8")))
    (v4, v4_cfg), (v5, v5_cfg) = read(v4_dir), read(v5_dir)
    tensors, config, worst = combine(v4, v5, v4_cfg, v5_cfg)
    if worst > 1e-6:
        raise ValueError(f"stacked adapter is off by {worst:.2e} (relative)")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    record = {"what": "V5 = V4 adapter + GRPO LoRA, stacked into one rank-16 LoRA (grpo_combine.py)",
              "v4": {"repo": tv.V4_HUB_REPO, "revision": tv.V4_HUB_REVISION, "sha256": tv.V4_ADAPTER_SHA},
              "v5_checkpoint_sha256": sha256(v5_dir / "adapter_model.safetensors"),
              "combined_sha256": sha256(out_dir / "adapter_model.safetensors"),
              "modules": len(tensors) // 2, "rank": config["r"], "lora_alpha": config["lora_alpha"],
              "max_relative_error": worst}
    (out_dir / "combine.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("v5_checkpoint", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(main(args.v5_checkpoint, args.out_dir), indent=2))
