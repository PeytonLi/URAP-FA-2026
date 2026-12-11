"""Owned-pod worker for V5 GRPO stages (docs/GRPO_DESIGN.md §11): GRPO_PROBE_ACTION picks the script (ACTIONS).

Same detach / status / stop / package protocol as remote_textvqa.py, which runpod_grpo.py drives.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIVATE = HERE / "data/private"
ACTIVE = PRIVATE / "remote_active.json"
STOP = PRIVATE / "remote_stop"
SUMMARY = PRIVATE / "remote_summary.json"
LOG = PRIVATE / "remote_worker.log"
MODE = "grpo"
# action -> (script, results/v5 folder, the result file that marks it complete)
ACTIONS = {"run": ("grpo_probe.py", "gate1", "summary.json"), "merge-check": ("grpo_probe.py", "gate1", "merge_check.json"),
           "smoke": ("grpo_train.py", "gate2", "summary.json"), "short": ("grpo_train.py", "gate3", "summary.json"),
           "full": ("grpo_train.py", "gate4", "summary.json"),
           **{a: ("grpo_eval.py", "gate5", a + ".json")
              for a in ("eval-iat", "eval-panel", "eval-misc", "eval-tv5", "eval-v5rest")},
           # DPO (results/dpo/<folder>); the script's own action name is in SCRIPT_ACTIONS
           "dpo-base": ("dpo_generate.py", "base-answers", "summary.json"),
           "dpo-main": ("dpo_train.py", "main", "summary.json"), "dpo-edit": ("dpo_train.py", "edit", "summary.json"),
           "dpo-textvqa": ("dpo_train.py", "textvqa", "summary.json")}
SCRIPT_ACTIONS = {"dpo-base": "base-answers", "dpo-main": "main", "dpo-edit": "edit", "dpo-textvqa": "textvqa"}
# --package and --status run in fresh ssh shells without the launch env, so detach() saves the action to disk
# (before this, mid-run snapshots of Gate 2 packaged the empty Gate 1 folder).
ACTION_FILE = PRIVATE / "remote_action"
ACTION = os.environ.get("GRPO_PROBE_ACTION") or (ACTION_FILE.read_text().strip() if ACTION_FILE.is_file() else "run")
SCRIPT, STAGE_DIR, RESULT = ACTIONS.get(ACTION, (None, "gate1", None))
OUT_ROOT = REPO / "results" / ("dpo" if ACTION.startswith("dpo-") else "v5") / STAGE_DIR
# Everything the bundled code imports at load time (test_grpo_gate1.py checks this against the code).
# transformers/peft pinned to the versions the CPU rehearsal ran, so later stages match Gate 1.
PIP_PACKAGES = ["transformers==5.14.0", "peft==0.21.0", "accelerate", "pillow", "huggingface_hub", "safetensors",
                "sentencepiece", "protobuf", "jinja2>=3.1.6", "numpy", "matplotlib", "certifi", "trl==1.18.2"]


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
    return {"summary": summary, "worker_running": owned_pid_running(pid),
            "child_running": owned_pid_running(active.get("child_pid"))}


def detach():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    ACTION_FILE.write_text(ACTION, encoding="utf-8")
    with LOG.open("a", encoding="utf-8") as output:
        child = subprocess.Popen([sys.executable, str(HERE / "remote_grpo.py")], stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    return {"worker_pid": child.pid}


def stop():
    STOP.parent.mkdir(parents=True, exist_ok=True)
    STOP.touch()
    if ACTIVE.exists():
        child = json.loads(ACTIVE.read_text()).get("child_pid")
        if child:
            try:
                if str(HERE).encode() not in (Path("/proc") / str(child) / "cmdline").read_bytes():
                    raise ValueError("Stop refused: PID is not an owned worker child")
                os.kill(child, signal.SIGINT)
            except (ProcessLookupError, FileNotFoundError):
                pass


def install_deps(python: str) -> None:
    subprocess.run([python, "-m", "pip", "install", "-q", "torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0",
                    "--index-url", "https://download.pytorch.org/whl/cu124"], check=True, timeout=1800)
    subprocess.run([python, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *PIP_PACKAGES],
                   check=True, timeout=1800)
    subprocess.run([python, "-c", "import torch, transformers, peft; assert torch.cuda.is_available(); "
                    "print('torch', torch.__version__, torch.cuda.get_device_name(0)); "
                    "print('transformers', transformers.__version__, 'peft', peft.__version__)"],
                   check=True, timeout=180)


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


def package_outputs(require_complete: bool = True, light: bool = False) -> dict:
    """light (mid-run snapshots): leave out trainer/ checkpoints, which would otherwise be re-sent every 10 min.
    Snapshots use their own staging folder and file names: sharing them with the final package let a snapshot
    delete files the worker was archiving (Gate 4, 2026-11-23).
    Checkpoints never carry their tokenizer.json copy (33 MB, the base model's; resuming does not need it)."""
    summary = OUT_ROOT / RESULT
    if require_complete and not summary.is_file():
        raise FileNotFoundError(ACTION + " result missing; refusing empty package")
    tag = "snapshot" if light else "outputs"
    staging = PRIVATE / ("snapshot_staging" if light else "package_staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    sources = list(OUT_ROOT.rglob("*")) if OUT_ROOT.exists() else []
    sources += [PRIVATE / n for n in ("remote_worker.log", "remote_summary.json") if (PRIVATE / n).is_file()]
    files = {}
    for path in sources:
        if not path.is_file() or path.is_symlink():
            continue
        if path.is_relative_to(OUT_ROOT / "trainer") and (light or path.name == "tokenizer.json"):
            continue
        rel = (STAGE_DIR + "/" + path.relative_to(OUT_ROOT).as_posix() if path.is_relative_to(OUT_ROOT)
               else "diagnostics/" + path.name)
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
        files[rel] = sha(dest)
    if not files:
        raise FileNotFoundError("Nothing to package from the GRPO worker")
    archive = PRIVATE / f"remote_{tag}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for rel in sorted(files):
            tar.add(staging / rel, arcname=rel)
    payload = {"files": files, "archive_sha256": sha(archive), "summary": summary.is_file()}
    save_json(PRIVATE / f"remote_{tag}_checksums.json", payload)
    return payload


def main() -> int:
    max_seconds = float(os.environ.get("GRPO_MAX_SECONDS", "3600"))
    if ACTION not in ACTIONS:
        raise SystemExit("unknown GRPO_PROBE_ACTION " + ACTION)
    save_json(SUMMARY, {"status": "starting", "mode": MODE, "action": ACTION,
                        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    save_json(ACTIVE, {"worker_pid": os.getpid(), "child_pid": os.getpid(), "phase": "bootstrap"})
    try:
        install_deps(sys.executable)
        hub_login_from_path()
        if STOP.exists():
            raise RuntimeError("Stop requested before " + ACTION)
        cmd = [sys.executable, "-u", str(HERE / SCRIPT), SCRIPT_ACTIONS.get(ACTION, ACTION), "--max-seconds", str(max_seconds)]
        if os.environ.get("GRPO_LEARNING_RATE"):
            cmd += ["--learning-rate", os.environ["GRPO_LEARNING_RATE"]]
        if os.environ.get("GRPO_RESUME"):
            cmd += ["--resume", os.environ["GRPO_RESUME"]]
        child = subprocess.Popen(cmd, cwd=str(HERE))
        save_json(ACTIVE, {"worker_pid": os.getpid(), "child_pid": child.pid, "phase": ACTION})
        if child.wait():
            raise RuntimeError(f"{SCRIPT} exited {child.returncode}")
        result = json.loads((OUT_ROOT / RESULT).read_text(encoding="utf-8"))
        package_outputs(require_complete=True)
        save_json(SUMMARY, {"status": "stage_complete", "mode": MODE, "action": ACTION,
                            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "passed": next((result[k] for k in ("gate1_passed", "gate2_passed", "gate3_passed", "passed")
                                            if k in result), None)})
        return 0
    except BaseException as exc:
        save_json(SUMMARY, {"status": "failed", "mode": MODE, "error": str(exc)[:2000],
                            "error_type": type(exc).__name__, "traceback": traceback.format_exc()[-4000:]})
        try:
            package_outputs(require_complete=False)
        except Exception:
            traceback.print_exc()
        raise
    finally:
        ACTIVE.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--status", type=int, default=None)
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--light", action="store_true", help="with --package: leave out trainer/ checkpoints")
    args = parser.parse_args()
    if args.detach:
        print(json.dumps(detach()))
    elif args.stop:
        stop()
        print(json.dumps({"stopped": True}))
    elif args.status is not None:
        print(json.dumps(worker_status(args.status)))
    elif args.package:
        print(json.dumps(package_outputs(require_complete=False, light=args.light)))
    else:
        raise SystemExit(main())
