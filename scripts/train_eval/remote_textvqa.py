"""Owned-pod worker: TextVQA validation for Gemma-3 base and ORPO V4."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ACTIVE = HERE / "data/private/remote_active.json"
STOP = HERE / "data/private/remote_stop"
SUMMARY = HERE / "data/private/remote_summary.json"
LOG = HERE / "data/private/remote_worker.log"
OUT_ROOT = REPO / "results" / "v4" / "textvqa"


def sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def owned_pid_running(pid) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        return (str(HERE) + "/").encode() in (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except FileNotFoundError:
        return False


def worker_status(pid):
    summary = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    active = json.loads(ACTIVE.read_text()) if ACTIVE.exists() else {}
    return {
        "summary": summary,
        "worker_running": owned_pid_running(pid),
        "child_running": owned_pid_running(active.get("child_pid")),
    }


def detach():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as output:
        child = subprocess.Popen(
            [sys.executable, str(HERE / "remote_textvqa.py")],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return {"worker_pid": child.pid}


def stop():
    STOP.parent.mkdir(parents=True, exist_ok=True)
    STOP.touch()
    if ACTIVE.exists():
        active = json.loads(ACTIVE.read_text())
        child = active.get("child_pid")
        if child:
            try:
                cmdline = Path("/proc") / str(child) / "cmdline"
                if str(HERE).encode() not in cmdline.read_bytes():
                    raise ValueError("Stop refused: PID is not an owned worker child")
                os.kill(child, signal.SIGINT)
            except (ProcessLookupError, FileNotFoundError):
                pass


def install_deps(python: str) -> None:
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "-q",
            "torch==2.6.0",
            "torchvision==0.21.0",
            "torchaudio==2.6.0",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
        ],
        check=True,
        timeout=1800,
    )
    packages = [
        "transformers>=4.51.0",
        "peft>=0.14.0",
        "accelerate",
        "datasets",
        "pillow",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "jinja2>=3.1.6",
        "matplotlib",
        "numpy",
        "scipy",
    ]
    subprocess.run(
        [python, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *packages],
        check=True,
        timeout=1800,
    )
    subprocess.run(
        [
            python,
            "-c",
            "import torch, transformers, peft, datasets; "
            "assert torch.cuda.is_available(); "
            "print('torch', torch.__version__, torch.cuda.get_device_name(0)); "
            "print('transformers', transformers.__version__, 'peft', peft.__version__)",
        ],
        check=True,
        timeout=180,
    )


def hub_login_from_path() -> None:
    token_path = os.environ.get("HF_TOKEN_PATH", "").strip()
    if not token_path:
        raise RuntimeError("HF_TOKEN_PATH missing")
    token = Path(token_path).read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("HF token file empty")
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    from huggingface_hub import login

    login(token=token, add_to_git_credential=False)


def package_outputs(require_both: bool = True) -> dict:
    base_sum = OUT_ROOT / "base" / "summary.json"
    orpo_sum = OUT_ROOT / "orpo_v4" / "summary.json"
    if require_both and not (base_sum.is_file() and orpo_sum.is_file()):
        raise FileNotFoundError("TextVQA summaries missing; refusing empty package")
    staging = HERE / "data/private/package_staging"
    if staging.exists():
        import shutil

        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    files = {}
    sources = []
    if OUT_ROOT.exists():
        sources.extend(OUT_ROOT.rglob("*"))
    for name in ("remote_worker.log", "remote_summary.json"):
        path = HERE / "data/private" / name
        if path.is_file():
            sources.append(path)
    for path in sources:
        if not path.is_file() or path.is_symlink():
            continue
        if OUT_ROOT.exists() and path.is_relative_to(OUT_ROOT):
            rel = "textvqa/" + path.relative_to(OUT_ROOT).as_posix()
        else:
            rel = "diagnostics/" + path.name
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
        files[rel] = sha(dest)
    if not files:
        raise FileNotFoundError("Nothing to package from TextVQA worker")
    archive = HERE / "data/private/remote_outputs.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for rel in sorted(files):
            tar.add(staging / rel, arcname=rel)
    payload = {
        "files": files,
        "archive_sha256": sha(archive),
        "base_summary": base_sum.is_file(),
        "orpo_summary": orpo_sum.is_file(),
    }
    save_json(HERE / "data/private/remote_outputs_checksums.json", payload)
    return payload


def run_one(condition: str, limit: int | None, max_seconds: float) -> None:
    cmd = [
        sys.executable,
        "-u",
        str(HERE / "textvqa_eval.py"),
        "--condition",
        condition,
        "--output-root",
        str(OUT_ROOT),
        "--max-seconds",
        str(max_seconds),
    ]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    child = subprocess.Popen(cmd, cwd=str(HERE))
    save_json(
        ACTIVE,
        {"worker_pid": os.getpid(), "child_pid": child.pid, "phase": "textvqa_" + condition},
    )
    code = child.wait()
    if code:
        raise RuntimeError(f"textvqa_eval {condition} exited {code}")


def write_comparison() -> dict:
    base = json.loads((OUT_ROOT / "base" / "summary.json").read_text(encoding="utf-8"))
    orpo = json.loads((OUT_ROOT / "orpo_v4" / "summary.json").read_text(encoding="utf-8"))
    delta = float(orpo["soft_accuracy"]) - float(base["soft_accuracy"])
    comparison = {
        "base_soft_accuracy": base["soft_accuracy"],
        "orpo_v4_soft_accuracy": orpo["soft_accuracy"],
        "delta_orpo_minus_base": delta,
        "n": base["n"],
        "limit": base.get("limit"),
        "interpretation": (
            "ORPO V4 higher than base"
            if delta > 0.005
            else "ORPO V4 lower than base"
            if delta < -0.005
            else "ORPO V4 ≈ base (within 0.5 pp)"
        ),
    }
    save_json(OUT_ROOT / "comparison.json", comparison)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = ["base", "orpo_v4"]
    vals = [base["soft_accuracy"] * 100, orpo["soft_accuracy"] * 100]
    bars = ax.bar(labels, vals, color=["#4C78A8", "#F58518"])
    ax.bar_label(bars, fmt="%.2f")
    ax.set_ylabel("TextVQA soft accuracy (%)")
    ax.set_title("TextVQA validation: base vs ORPO V4")
    ax.set_ylim(0, max(vals) * 1.25 + 1)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "comparison_soft_accuracy.png", dpi=140)
    plt.close(fig)
    return comparison


def main() -> int:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    limit_env = os.environ.get("TEXTVQA_LIMIT", "").strip()
    limit = int(limit_env) if limit_env else None
    # Wall budget shared across both conditions (leave margin for packaging).
    max_seconds = float(os.environ.get("TEXTVQA_MAX_SECONDS", "10000"))
    save_json(
        SUMMARY,
        {
            "status": "starting",
            "mode": "textvqa_base_orpo_v4",
            "limit": limit,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    save_json(ACTIVE, {"worker_pid": os.getpid(), "child_pid": os.getpid(), "phase": "bootstrap"})
    try:
        install_deps(sys.executable)
        hub_login_from_path()
        if STOP.exists():
            raise RuntimeError("Stop requested before TextVQA")
        # Split remaining time roughly in half, with a floor so a late start still finishes one.
        half = max(1800.0, (max_seconds - 600) / 2)
        run_one("base", limit, half)
        if STOP.exists():
            raise RuntimeError("Stop requested after base TextVQA")
        run_one("orpo_v4", limit, half)
        comparison = write_comparison()
        package_outputs(require_both=True)
        save_json(
            SUMMARY,
            {
                "status": "textvqa_complete",
                "mode": "textvqa_base_orpo_v4",
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "comparison": comparison,
            },
        )
        return 0
    except BaseException as exc:
        save_json(
            SUMMARY,
            {
                "status": "failed",
                "mode": "textvqa_base_orpo_v4",
                "error": str(exc)[:2000],
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc()[-4000:],
            },
        )
        try:
            package_outputs(require_both=False)
        except Exception:
            traceback.print_exc()
        raise
    finally:
        if ACTIVE.exists():
            ACTIVE.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--status", type=int, default=None)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if args.detach:
        print(json.dumps(detach()))
        raise SystemExit(0)
    if args.stop:
        stop()
        print(json.dumps({"stopped": True}))
        raise SystemExit(0)
    if args.status is not None:
        print(json.dumps(worker_status(args.status)))
        raise SystemExit(0)
    if args.package:
        print(json.dumps(package_outputs(require_both=False)))
        raise SystemExit(0)
    raise SystemExit(main())
