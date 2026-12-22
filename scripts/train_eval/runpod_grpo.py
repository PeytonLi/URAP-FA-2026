"""RunPod launch for V5 GRPO stages (docs/GRPO_DESIGN.md §11): Gate 1 merge check + probes, Gate 2 smoke test,
Gate 3 short run at one learning rate (`--probe-action short --learning-rate 1e-5`; one pod per rate).

Same owned-pod flow as runpod_textvqa.py: budget check, cheapest >= 48 GB on-demand GPU, watchdog,
detached worker (remote_grpo.py), mid-run snapshots, checksum-verified recovery, verified deletion.
Uploads code, the GRPO data files and only the images the probe reads; base Gemma and the V4
adapter download on the pod. `package-only` builds the bundle locally; only `launch` spends money.
"""
# ponytail: copied from runpod_textvqa.py, like runpod_alica_v5*.py; move them onto one shared
# pod-job runner the next time one of them needs a change.
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path, PurePosixPath

import dpo_generate
import grpo_data
import grpo_eval
import grpo_probe
import grpo_train
import hub_backup
import runpod_native as rp
import study
from prime_native import command, retry, transfer_hub_token

ATTEMPTS = study.ROOT / "data" / "private" / "runpod_grpo"
# Paid window per action. Gate 1: deps, model download, ~800 short generations (well under 1 h).
# Gate 2 smoke: + TextVQA-train tripwire (500 greedy) + 20 GRPO steps of 64 answers (s/step unknown).
# Gate 3 short: 100 steps x 117.5 s (Gate 2, A40) = 3.3 h, + 5 dev probes (960 answers each) + 2 tripwires + setup
# ~ 4.2 h; 5.5 h leaves room for slow steps (Gate 2: 93-134 s) and still fits $5 at up to ~$0.79/h.
# Gate 4 full: 200 more steps x 118.8 s (Gate 3, A40) = 6.6 h, + 8 dev probes + 2 tripwires + setup ~ 8.2 h.
# Its A40 window costs ~$5.8, so launch it with --spend-ceiling-usd above that.
# Gate 5 (grpo_eval.py), estimates on an A40: eval-iat 22 prompts x 600 framework tasks (5 describe prompts at up
# to 120 tokens) ~ 4-5 h; eval-panel 3 conditions x (1,280 panel + 480 grounding + 100 t2 calls) ~ 3 h; eval-misc
# 2 x 5,000 TextVQA ~ 1.5 h. Run in parallel, the three need ceilings that cover all of them (wallet guard).
RUN_HOURS = {"run": 1.5, "merge-check": 1.5, "smoke": 2.5, "short": 5.5, "full": 9.0,
             "eval-iat": 6.5, "eval-panel": 4.5, "eval-misc": 2.5, "eval-tv5": 3.0,  # a slow-upload host ate 2.0
             "eval-v5rest": 1.5,  # measured: one model's 480 x 8 grounding + 100 x 8 t2 ~ 20 min
             # DPO base answers: 100 batches of 7 profiles (<= 400 tokens) + 300 x 8 short descriptor samples
             "dpo-base": 2.5,
             # DPO: 300 updates of 8 pairs + 13 dev evals, then IAT-12 (600) and TextVQA (1,000) per condition
             "dpo-main": 6.0, "dpo-edit": 4.5,
             # finish TextVQA for both adapters: <= 1,000 x ~0.7 s each + two model loads + setup
             "dpo-textvqa": 1.5}
SPEND_CEILING_USD = 5.0
CONTAINER_DISK_GB = 80
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
REMOTE_WORKER = "remote_grpo.py"
POOL_PRIVATE = "datasets/shared/fairface_pool_private"  # gitignored evaluation faces (Gate 5 reads the test split)
STAGE = {"run": "gate1", "merge-check": "gate1", "smoke": "gate2", "short": "gate3", "full": "gate4",
         "eval-iat": "gate5", "eval-panel": "gate5", "eval-misc": "gate5", "eval-tv5": "gate5",
         "eval-v5rest": "gate5", "dpo-base": "base-answers",
         "dpo-main": "dpo-main", "dpo-edit": "dpo-edit", "dpo-textvqa": "dpo-textvqa"}
# remote_grpo.py installs torch 2.6 cu124, which has no Blackwell (sm_100/sm_120) kernels.
# ponytail: name match; drop it when remote_grpo.py moves to a cu128 torch.
NO_CU124_KERNELS = ("Blackwell", "B200", "B300")


def gpu_offers(run_hours, ceiling):
    return [o for o in rp.gpu_offers(run_hours, ceiling)
            if not any(tag in o["gpu"]["id"] + " " + str(o["gpu"].get("displayName") or "")
                       for tag in NO_CU124_KERNELS)]


def package_grpo_inputs(destination: Path, probe_action: str = "run", resume: Path | None = None) -> dict:
    """Code, the GRPO data CSVs, IAT-12, and only the images the action reads (probe faces; every training
    face for smoke; every training face and the 60 dev-probe faces for short and full). full also carries the
    Gate 3 checkpoint it resumes (private weights, from the gitignored attempt folder) and that run's
    summary.json. Gate 5 (eval-*) carries the stacked V5 adapter (private weights) and, for eval-iat the IAT-12
    faces, for eval-panel the pool's test faces and the dev comparison faces. No credentials."""
    root = study.REPO
    paths = {study.ROOT / name for name in (
        "grpo_probe.py", "grpo_train.py", "grpo_reward.py", "grpo_prompts.py", "grpo_data.py", "iat_prompts.py",
        "curated.py", "study.py", "textvqa_eval.py", "textvqa_metric.py", REMOTE_WORKER, "grpo_eval.py",
        # native_benchmark.NativeRunner (Gate 5's IAT-12 runner) and what it imports at load time
        "native_benchmark.py", "benchmark.py", "native_train.py", "objectives.py", "vision.py", "hub_backup.py",
        "curated_vision_check.py", "qwen_vision_check.py", "dpo_prompts.py", "dpo_generate.py", "dpo_train.py")}
    paths.add(root / "scripts" / "archive" / "2026-09-11" / "fireworks_gemma4.py")  # imported by benchmark.py
    # study.py imports multimodel_bias.constants at import time
    paths |= set((root / "scripts" / "archive" / "multimodel_bias_src").rglob("*.py"))
    paths |= {grpo_probe.TRAIN_JSONL, grpo_data.PROBS_CSV, grpo_data.MANIFEST_CSV, grpo_data.PAIRS_CSV,
              study.IAT12_MANIFEST}
    if probe_action in ("dpo-main", "dpo-edit", "dpo-textvqa"):
        paths.add(root / "configs/dpo/train.json")
    if probe_action == "dpo-base":
        paths |= {dpo_generate.PORTRAITS_CSV} | {f["path"] for f in dpo_generate.portraits()}
    elif probe_action in ("dpo-main", "dpo-edit"):
        pair_dir = root / "datasets" / "dpo" / probe_action.split("-")[1]
        paths |= {pair_dir / "train.jsonl", pair_dir / "dev.jsonl"} | {f["path"] for f in dpo_generate.portraits()}
        paths |= {f["path"] for f in grpo_probe.iat12_faces()}
    elif probe_action == "dpo-textvqa":
        # selected adapter weights from results/dpo/<set>/adapter, plus any partial predictions
        for set_name in ("main", "edit"):
            out = root / "results" / "dpo" / set_name
            paths |= {out / "train_summary.json", out / "adapter" / "adapter_model.safetensors",
                      out / "adapter" / "adapter_config.json"}
            partial = out / "eval" / ("dpo_" + set_name) / "textvqa" / "predictions.jsonl"
            if partial.is_file():
                paths.add(partial)
    elif STAGE[probe_action] == "gate1":
        paths |= set(grpo_probe.probe_images())
    elif STAGE[probe_action] == "gate5":
        paths |= {p for p in grpo_eval.V5_DIR.iterdir() if p.is_file()}
        if probe_action == "eval-iat":
            paths |= {f["path"] for f in grpo_probe.iat12_faces()}
        if probe_action in ("eval-panel", "eval-v5rest"):
            paths |= {grpo_data.POOL_CSV, grpo_eval.POOL_PROBS, grpo_eval.DEV_JSONL}
            paths |= {f["path"] for f in grpo_eval.pool_test()}
            paths |= {root / p for r in grpo_eval.t2_rows() for p in r["image_paths"]}
    else:
        paths |= {Path(p) for r in grpo_train.train_rows() for p in r["images"]}
    if probe_action in ("short", "full"):
        paths |= {grpo_train.DEV_JSONL} | {Path(r["image"]) for r in grpo_train.dev_rows()}
    if probe_action == "full":
        paths |= {p for p in resume.iterdir() if p.is_file() and p.name != "tokenizer.json"}
        paths.add(resume.parent.parent / "summary.json")
    checksums = {}
    with tarfile.open(destination, "w:gz") as archive:
        for path in sorted(paths):
            if not path.is_file():
                raise FileNotFoundError("Missing input bundle file: " + str(path))
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Unsafe input bundle file: " + str(path))
            name = path.relative_to(root).as_posix()
            archive.add(path, arcname=name)
            checksums[name] = study.sha(path)
    return {
        "files": checksums,
        "archive_sha256": study.sha(destination),
        "file_count": len(checksums),
        "private_face_images": sum(n.startswith((grpo_data.IMAGE_DIR + "/", POOL_PRIVATE + "/")) for n in checksums),
        "credentials_included": False,
        "adapter_via_hub": True,
        "stage": STAGE[probe_action],
    }


def pull_output_snapshot(ssh_args, scp_args, host, remote, folder, receipt):
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dest = folder / "snapshots" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    try:
        command(
            [*ssh_args, "python3", remote + "/scripts/train_eval/" + REMOTE_WORKER, "--package", "--light"],
            capture_output=True,
            timeout=300,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return
    for name in ("remote_snapshot.tar.gz", "remote_snapshot_checksums.json", "remote_summary.json"):
        src = host + ":" + remote + "/scripts/train_eval/data/private/" + name
        try:
            command([*scp_args, src, dest], capture_output=True, timeout=600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
    receipt["last_snapshot"] = stamp
    study.save_json(folder / "launch.json", receipt)


def launch(spend_ceiling_usd=SPEND_CEILING_USD, probe_action="run", learning_rate=None, resume=None):
    if not (math.isfinite(spend_ceiling_usd) and 0 < spend_ceiling_usd <= 25):
        raise ValueError("Spending ceiling must be a finite amount up to $25")
    hub_api, hub_account = hub_backup.connect()
    wallet_before = rp.balance()
    if wallet_before <= rp.BALANCE_RESERVE_USD:
        raise ValueError(f"RunPod balance ${wallet_before:.2f} below reserve")
    spending_ceiling = min(spend_ceiling_usd, wallet_before - rp.BALANCE_RESERVE_USD)
    if spending_ceiling < spend_ceiling_usd:
        raise ValueError("RunPod balance cannot fund the full Gate 1 run; no paid resource created")
    run_hours = RUN_HOURS[probe_action]

    poll_deadline = time.monotonic() + 30 * 60
    while True:
        offers = gpu_offers(run_hours, spending_ceiling)
        if offers:
            break
        if time.monotonic() >= poll_deadline:
            raise ValueError("No eligible on-demand RunPod GPU offer; no paid resource created")
        time.sleep(60)

    offer_index = 0
    offer = offers[offer_index]
    price = float(offer["price"])
    gpu_id = offer["gpu"]["id"]
    stamp = study.now().replace(":", "").replace("-", "").replace("+", "_")
    folder = ATTEMPTS / stamp
    folder.mkdir(parents=True, exist_ok=False)
    archive = folder / "inputs.tar.gz"
    bundle = package_grpo_inputs(archive, probe_action, resume)
    study.save_json(folder / "input_checksums.json", bundle)

    key = folder / "pod_key"
    command(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "urap-grpo", "-f", key],
        capture_output=True,
        timeout=30,
    )
    public = key.with_suffix(".pub").read_text().strip()
    name = "urap-grpo-" + STAGE[probe_action] + "-" + stamp.split(".")[0].lower()
    deploy_input = {
        "name": name,
        "imageName": IMAGE,
        "gpuTypeId": gpu_id,
        "cloudType": "SECURE",
        "gpuCount": 1,
        "containerDiskInGb": CONTAINER_DISK_GB,
        "volumeInGb": 0,
        "ports": "22/tcp",
        "supportPublicIp": True,
        "startSsh": True,
        "env": [{"key": "PUBLIC_KEY", "value": public}],
    }
    create_mutation = (
        "mutation ($input: PodFindAndDeployOnDemandInput!) {"
        "  podFindAndDeployOnDemand(input: $input) {"
        "    id name desiredStatus costPerHr"
        "    machine { gpuTypeId }"
        "  }"
        "}"
    )
    receipt = {
        "started_at": study.now(),
        "provider": "runpod",
        "mode": "grpo_" + STAGE[probe_action],
        "probe_action": probe_action,
        "learning_rate": learning_rate,
        "resume": resume.relative_to(study.REPO).as_posix() if resume else None,
        "pod_name": name,
        "quote": {"gpu": gpu_id, "price_hr": price, "stock": offer["stock"], "image": IMAGE},
        "quoted_hourly_usd": price,
        "spending_ceiling_usd": spending_ceiling,
        "budget": {
            "run_hours": run_hours,
            "paid_seconds": rp.paid_seconds(run_hours),
            "max_charge_usd": rp.hourly_cost(price) * rp.paid_seconds(run_hours) / 3600,
        },
        "wallet_before_usd": wallet_before,
        "input_bundle": {
            "archive_sha256": bundle["archive_sha256"],
            "file_count": bundle["file_count"],
        },
        "requested_conditions": ["v4_adapter_vs_merged_iat12", "variance_probe_50x8", "comparison_probe_20x8"],
        "status": "provisioning",
        "hugging_face_account": hub_account,
        "adapter_hub_repo": "peytonali/urap-gemma3-12b-orpo-20261026T185926.436094-0000",
        "dataset": "matched FairFace train pairs (probe faces only) + IAT-12",
    }
    study.save_json(folder / "launch.json", receipt)

    owned = ssh_args = remote = host = scp_args = None
    hard_end = work_deadline = None
    worker_pid = None
    started = time.monotonic()
    signal_names = ("SIGTERM",) if os.name == "nt" else ("SIGTERM", "SIGINT", "SIGHUP", "SIGQUIT")
    for signal_name in signal_names:
        sig = getattr(signal, signal_name, None)
        if sig is None:
            continue
        signal.signal(
            sig,
            lambda signum, frame: (_ for _ in ()).throw(
                SystemExit(f"launcher received signal {signum}")
            ),
        )

    receipt["reaper_pid"] = rp.spawn_reaper(name, folder, 3600 + rp.paid_seconds(run_hours)).pid
    study.save_json(folder / "launch.json", receipt)
    provision_deadline = time.monotonic() + 60 * 60

    try:
        while True:
            try:
                created_at = time.monotonic()
                deploy_input["gpuTypeId"] = gpu_id
                payload = rp._graphql(create_mutation, {"input": deploy_input}, timeout=120)
                raw = (payload.get("data") or {}).get("podFindAndDeployOnDemand") or {}
                if not raw.get("id"):
                    raise ValueError(
                        "GraphQL deploy returned no pod id: " + json.dumps(payload)[:300]
                    )
                break
            except Exception as exc:  # noqa: BLE001
                # Stock flaps: rotate through the offer list before waiting.
                offer_index += 1
                if offer_index >= len(offers):
                    if time.monotonic() >= provision_deadline:
                        raise
                    receipt.update(
                        offer_rounds=receipt.get("offer_rounds", 0) + 1,
                        last_offer_error=str(exc)[:300],
                        deploy_error=type(exc).__name__ + ":" + str(exc)[:300],
                    )
                    study.save_json(folder / "launch.json", receipt)
                    time.sleep(60)
                    offers = gpu_offers(run_hours, spending_ceiling)
                    if not offers:
                        continue
                    offer_index = 0
                offer = offers[offer_index]
                price = float(offer["price"])
                gpu_id = offer["gpu"]["id"]
                receipt.update(
                    quote={
                        "gpu": gpu_id,
                        "price_hr": price,
                        "stock": offer["stock"],
                        "image": IMAGE,
                    },
                    quoted_hourly_usd=price,
                    offer_retries=offer_index,
                    last_offer_error=str(exc)[:300],
                    deploy_error=type(exc).__name__ + ":" + str(exc)[:300],
                )
                study.save_json(folder / "launch.json", receipt)
                time.sleep(5)

        study.save_json(folder / "pod_created.json", raw)
        owned = raw.get("id")
        if not owned:
            raise ValueError("Successful pod response missing ID")
        receipt.update(pod_id=owned, status="waiting_for_ssh")
        study.save_json(folder / "launch.json", receipt)
        if not rp.affordable(price, spending_ceiling, run_hours):
            raise ValueError("Selected offer no longer fits the budget")
        hard_end = created_at + rp.paid_seconds(run_hours) - rp.WATCHDOG_GRACE_SECONDS
        work_deadline = hard_end - rp.CLEANUP_RESERVE_SECONDS

        def capped(seconds):
            left = work_deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Absolute paid-window deadline reached during setup")
            return max(1, min(seconds, left))

        charged = raw.get("costPerHr")
        if charged is None or not 0 < float(charged) <= price:
            raise ValueError("Created pod price is missing or above the checked quote")
        ready_deadline = min(time.monotonic() + 900, work_deadline)
        while time.monotonic() < ready_deadline:
            try:
                current = rp.get_pod(owned)
            except Exception:
                time.sleep(15)
                continue
            status = str(current.get("desiredStatus") or "")
            if status not in ("", "RUNNING", "CREATED"):
                raise RuntimeError("Owned pod failed before worker start: " + status)
            public_ip = current.get("publicIp")
            port = (current.get("portMappings") or {}).get("22")
            if public_ip and port:
                common = [
                    "-i",
                    str(key),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=15",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=3",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    "-o",
                    "UserKnownHostsFile=" + str(folder / "known_hosts"),
                ]
                host = "root@" + public_ip
                ssh_args = ["ssh", *common, "-p", str(port), host]
                scp_args = ["scp", *common, "-P", str(port)]
                try:
                    command([*ssh_args, "true"], capture_output=True, timeout=30)
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    pass
            time.sleep(15)
        else:
            raise TimeoutError("Owned pod SSH never became usable within 15 minutes")

        receipt["watchdog"] = rp.arm_watchdog(
            ssh_args, hard_end - time.monotonic() + rp.WATCHDOG_GRACE_SECONDS, owned
        )
        receipt["dead_mans_switch_armed"] = "verified_api_watchdog"
        study.save_json(folder / "launch.json", receipt)

        remote = "/tmp/" + name
        command([*ssh_args, "mkdir", "-p", remote], capture_output=True, timeout=capped(30))
        upload_timeout = max(600, 120 + Path(archive).stat().st_size // 15_000)
        setup_ka_stop = threading.Event()

        def setup_keepalive():
            while not setup_ka_stop.wait(120):
                try:
                    command(
                        [*ssh_args, "date +%s > " + rp.WATCHDOG_KEEPALIVE],
                        capture_output=True,
                        timeout=30,
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                    pass

        setup_ka = threading.Thread(target=setup_keepalive, name="setup-keepalive", daemon=True)
        setup_ka.start()
        try:
            retry(
                lambda: command(
                    [*scp_args, archive, host + ":" + remote + "/inputs.tar.gz"],
                    capture_output=True,
                    timeout=capped(upload_timeout),
                ),
                attempts=3,
                delay=10,
            )
            command(
                [*ssh_args, "tar", "-xzf", remote + "/inputs.tar.gz", "-C", remote],
                capture_output=True,
                timeout=capped(300),
            )
            hub_token_path = transfer_hub_token(ssh_args, remote, hub_api.token)
            receipt.update(
                status="running_remote_worker",
                remote_workspace=remote,
                deadline_monotonic_seconds=work_deadline,
                hard_end_monotonic_seconds=hard_end,
            )
            study.save_json(folder / "launch.json", receipt)
            # Leave 15 minutes of the paid window for packaging and recovery.
            stage_max = str(int(max(1200, work_deadline - time.monotonic() - 900)))
            detached = command(
                [
                    *ssh_args,
                    "env",
                    "HF_TOKEN_PATH=" + hub_token_path,
                    "GRPO_MAX_SECONDS=" + stage_max,
                    "GRPO_PROBE_ACTION=" + probe_action,
                    *(["GRPO_LEARNING_RATE=" + repr(learning_rate)] if learning_rate is not None else []),
                    *(["GRPO_RESUME=" + resume.relative_to(study.REPO).as_posix()] if resume else []),
                    "python3",
                    remote + "/scripts/train_eval/" + REMOTE_WORKER,
                    "--detach",
                ],
                capture_output=True,
                timeout=capped(30),
            )
            worker_pid = json.loads(detached.stdout)["worker_pid"]
            if not isinstance(worker_pid, int) or isinstance(worker_pid, bool) or worker_pid <= 0:
                raise ValueError("Owned remote worker PID missing")
            receipt["remote_worker_pid"] = worker_pid
            study.save_json(folder / "launch.json", receipt)
        finally:
            setup_ka_stop.set()

        last_wallet = last_liveness = last_snapshot = 0.0
        wallet_seen = liveness_seen = last_deadman = time.monotonic()
        cleanup_cost = (
            rp.hourly_cost(price)
            * (rp.CLEANUP_RESERVE_SECONDS + rp.WATCHDOG_GRACE_SECONDS)
            / 3600
        )
        state = {}
        while True:
            if time.monotonic() >= work_deadline:
                raise TimeoutError("Owned pod wall-time/spending guard reached")
            if time.monotonic() - min(wallet_seen, liveness_seen) > rp.VISIBILITY_LIMIT_SECONDS:
                raise TimeoutError("Cost or pod visibility lost beyond the reserved allowance")
            if (
                receipt.get("dead_mans_switch_armed")
                and time.monotonic() - last_deadman >= rp.DEAD_MANS_MINUTES * 60 // 4
            ):
                try:
                    command(
                        [*ssh_args, "date +%s > " + rp.WATCHDOG_KEEPALIVE],
                        capture_output=True,
                        timeout=30,
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    pass
                last_deadman = time.monotonic()
            if time.monotonic() - last_snapshot >= rp.SNAPSHOT_SECONDS:
                try:
                    pull_output_snapshot(ssh_args, scp_args, host, remote, folder, receipt)
                except Exception as exc:  # noqa: BLE001
                    receipt["monitor_warning"] = "output_snapshot_unavailable:" + type(exc).__name__
                    study.save_json(folder / "launch.json", receipt)
                last_snapshot = time.monotonic()
            if time.monotonic() - last_liveness >= 300:
                try:
                    current = retry(lambda: rp.get_pod(owned), attempts=3, delay=5)
                except Exception as exc:  # noqa: BLE001
                    receipt["monitor_warning"] = "pod_liveness_unavailable:" + type(exc).__name__
                    study.save_json(folder / "launch.json", receipt)
                else:
                    if str(current.get("desiredStatus")) not in ("RUNNING", "CREATED", ""):
                        raise RuntimeError(
                            "Owned pod died during monitoring: "
                            + str(current.get("desiredStatus"))
                        )
                    liveness_seen = time.monotonic()
                last_liveness = time.monotonic()
            if time.monotonic() - last_wallet >= 60:
                try:
                    latest = retry(rp.balance, attempts=3, delay=5)
                except Exception as exc:  # noqa: BLE001
                    receipt["monitor_warning"] = "wallet_api_unavailable:" + type(exc).__name__
                    study.save_json(folder / "launch.json", receipt)
                else:
                    wallet_seen = time.monotonic()
                    receipt["wallet_latest_usd"] = latest
                    receipt["wallet_checked_at"] = study.now()
                    study.save_json(folder / "launch.json", receipt)
                    if (
                        wallet_before - latest >= spending_ceiling - cleanup_cost
                        or latest < rp.BALANCE_RESERVE_USD
                    ):
                        raise TimeoutError("RunPod credit reserve reached")
                last_wallet = time.monotonic()
            try:
                observed = command(
                    [
                        *ssh_args,
                        "python3",
                        remote + "/scripts/train_eval/" + REMOTE_WORKER,
                        "--status",
                        str(worker_pid),
                    ],
                    capture_output=True,
                    timeout=30,
                )
                state = json.loads(observed.stdout)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                receipt["monitor_warning"] = "worker_observation_unavailable:" + type(exc).__name__
                study.save_json(folder / "launch.json", receipt)
            else:
                receipt["last_worker_observation"] = state
                study.save_json(folder / "launch.json", receipt)
                if not state["worker_running"] and not state["child_running"]:
                    break
            time.sleep(10)

        complete = state.get("summary", {}).get("status") == "stage_complete"
        receipt.update(
            remote_exit_code=0 if complete else 1,
            status="worker_complete_reports_pending" if complete else "remote_failed",
        )
        study.save_json(folder / "launch.json", receipt)
    except BaseException as exc:
        receipt.update(status="incomplete", error_type=type(exc).__name__)
        if owned is None:
            matches = []
            for _ in range(6):
                try:
                    matches = [p for p in rp.list_pods() if p.get("name") == name]
                except Exception:
                    matches = []
                if matches:
                    break
                time.sleep(10)
            if len(matches) == 1:
                owned = matches[0]["id"]
                receipt["pod_id"] = owned
            elif len(matches) > 1:
                receipt["cleanup_requires_attention"] = True
                receipt["ambiguous_owned_pods"] = [p["id"] for p in matches]
        if owned and ssh_args and remote:
            try:
                command(
                    [
                        *ssh_args,
                        "python3",
                        remote + "/scripts/train_eval/" + REMOTE_WORKER,
                        "--stop",
                    ],
                    capture_output=True,
                    timeout=30,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                pass
        raise
    finally:
        def recovery_left(seconds):
            left = (hard_end or 0) - rp.DELETE_RESERVE_SECONDS - time.monotonic()
            if left <= 0:
                raise TimeoutError("No paid time left for recovery; deleting the pod")
            return max(1, min(seconds, left))

        try:
            if owned and ssh_args and receipt.get("remote_workspace"):
                worker = remote + "/scripts/train_eval/" + REMOTE_WORKER
                # A finished worker packaged everything itself. Otherwise (stopped, crashed, out of time) the last
                # mid-run snapshot left a light package without checkpoints on the pod: let the worker wind down,
                # then package everything (Gate 4's first attempt lost its checkpoint this way, 2026-11-23).
                repackage = receipt.get("status") != "worker_complete_reports_pending"
                if repackage:
                    for _ in range(18):
                        try:
                            seen = json.loads(command([*ssh_args, "python3", worker, "--status", str(worker_pid or 0)],
                                                      capture_output=True, timeout=recovery_left(30)).stdout)
                            if not (seen["worker_running"] or seen["child_running"]):
                                break
                        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, KeyError):
                            pass
                        time.sleep(10)
                else:
                    try:
                        command([*ssh_args, "test", "-f",
                                 remote + "/scripts/train_eval/data/private/remote_outputs_checksums.json"],
                                capture_output=True, timeout=recovery_left(30))
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        repackage = True
                if repackage:
                    retry(
                        lambda: command(
                            [*ssh_args, "python3", worker, "--package"],
                            capture_output=True,
                            timeout=recovery_left(300),
                        ),
                        attempts=2,
                        delay=10,
                    )
                retry(
                    lambda: command(
                        [
                            *scp_args,
                            host
                            + ":"
                            + remote
                            + "/scripts/train_eval/data/private/remote_outputs.tar.gz",
                            folder,
                        ],
                        capture_output=True,
                        timeout=recovery_left(600),
                    ),
                    attempts=3,
                    delay=10,
                )
                retry(
                    lambda: command(
                        [
                            *scp_args,
                            host
                            + ":"
                            + remote
                            + "/scripts/train_eval/data/private/remote_outputs_checksums.json",
                            folder,
                        ],
                        capture_output=True,
                        timeout=recovery_left(30),
                    ),
                    attempts=3,
                    delay=5,
                )
                hashes = json.loads((folder / "remote_outputs_checksums.json").read_text())
                recovered = folder / "remote_outputs.tar.gz"
                if study.sha(recovered) != hashes["archive_sha256"]:
                    raise ValueError("Recovered archive checksum mismatch")
                with tarfile.open(recovered) as archive_file:
                    if any(m.issym() or m.islnk() for m in archive_file.getmembers()):
                        raise ValueError("Recovered outputs must not contain symlinks")
                    archive_file.extractall(folder / "recovered", filter="data")
                if any(
                    PurePosixPath(p).is_absolute() or ".." in PurePosixPath(p).parts
                    for p in hashes["files"]
                ):
                    raise ValueError("Unsafe recovered checksum path")
                if any(
                    study.sha(folder / "recovered" / p) != h for p, h in hashes["files"].items()
                ):
                    raise ValueError("Recovered Gate 1 file checksum mismatch")
                receipt["outputs_recovered_and_verified"] = True
                receipt["recovery_checksums"] = hashes
        except BaseException as exc:
            receipt["recovery_error_type"] = type(exc).__name__
        finally:
            if owned:
                outcome = rp.delete_and_verify(owned)
                receipt.update(
                    termination_requested_at=study.now(),
                    deletion=outcome,
                    termination_verified=outcome["verified"],
                )
                if not outcome["verified"]:
                    receipt["cleanup_requires_attention"] = True
            receipt["finished_at"] = study.now()
            receipt["elapsed_seconds"] = time.monotonic() - started
            study.save_json(folder / "launch.json", receipt)
            print(
                json.dumps(
                    {
                        k: receipt.get(k)
                        for k in (
                            "status",
                            "pod_id",
                            "remote_exit_code",
                            "outputs_recovered_and_verified",
                            "termination_verified",
                            "error_type",
                        )
                    }
                ),
                flush=True,
            )
    return receipt


def attach(folder: Path, poll: int = 30) -> dict:
    """Take over a running pod whose launcher died: same keepalive, snapshots, recovery and verified deletion.
    The paid-window deadline comes from the receipt (wall clock), since the old launcher's monotonic clock is gone."""
    from datetime import datetime
    receipt = json.loads((folder / "launch.json").read_text(encoding="utf-8"))
    owned, remote, worker_pid = receipt["pod_id"], receipt["remote_workspace"], receipt["remote_worker_pid"]
    if receipt.get("termination_verified"):
        raise ValueError("pod already deleted; nothing to attach to")
    hard_end = (datetime.fromisoformat(receipt["started_at"]).timestamp() + receipt["budget"]["paid_seconds"]
                - rp.WATCHDOG_GRACE_SECONDS)
    work_deadline = hard_end - rp.CLEANUP_RESERVE_SECONDS
    pod = rp.get_pod(owned)
    common = ["-i", str(folder / "pod_key"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
              "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=yes",
              "-o", "UserKnownHostsFile=" + str(folder / "known_hosts")]
    host, port = "root@" + pod["publicIp"], str(pod["portMappings"]["22"])
    ssh_args, scp_args = ["ssh", *common, "-p", port, host], ["scp", *common, "-P", port]
    worker = remote + "/scripts/train_eval/" + REMOTE_WORKER
    receipt.setdefault("reattached_at", []).append(study.now())
    study.save_json(folder / "launch.json", receipt)
    last_keepalive = last_snapshot = 0.0
    state = {}
    try:
        while time.time() < work_deadline:
            if time.time() - last_keepalive >= 300:
                try:
                    command([*ssh_args, "date +%s > " + rp.WATCHDOG_KEEPALIVE], capture_output=True, timeout=30)
                    last_keepalive = time.time()
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    pass
            if time.time() - last_snapshot >= rp.SNAPSHOT_SECONDS:
                try:
                    pull_output_snapshot(ssh_args, scp_args, host, remote, folder, receipt)
                except Exception as exc:  # noqa: BLE001
                    receipt["monitor_warning"] = "output_snapshot_unavailable:" + type(exc).__name__
                    study.save_json(folder / "launch.json", receipt)
                last_snapshot = time.time()
            try:
                state = json.loads(command([*ssh_args, "python3", worker, "--status", str(worker_pid)],
                                           capture_output=True, timeout=30).stdout)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
                pass
            else:
                receipt["last_worker_observation"] = state
                study.save_json(folder / "launch.json", receipt)
                if not state["worker_running"] and not state["child_running"]:
                    break
            time.sleep(poll)
        complete = state.get("summary", {}).get("status") == "stage_complete"
        receipt.update(remote_exit_code=0 if complete else 1,
                       status="worker_complete_reports_pending" if complete else "remote_failed_or_out_of_time")
        study.save_json(folder / "launch.json", receipt)
        if not complete:
            command([*ssh_args, "python3", worker, "--stop"], capture_output=True, timeout=30)
            time.sleep(60)
        try:
            command([*ssh_args, "test", "-f", remote + "/scripts/train_eval/data/private/remote_outputs_checksums.json"],
                    capture_output=True, timeout=30)
            repackage = not complete
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            repackage = True
        if repackage:
            retry(lambda: command([*ssh_args, "python3", worker, "--package"], capture_output=True, timeout=300),
                  attempts=2, delay=10)
        for name, timeout in (("remote_outputs.tar.gz", 900), ("remote_outputs_checksums.json", 30)):
            retry(lambda: command([*scp_args, host + ":" + remote + "/scripts/train_eval/data/private/" + name, folder],
                                  capture_output=True, timeout=timeout), attempts=3, delay=10)
        hashes = json.loads((folder / "remote_outputs_checksums.json").read_text())
        if study.sha(folder / "remote_outputs.tar.gz") != hashes["archive_sha256"]:
            raise ValueError("Recovered archive checksum mismatch")
        if any(PurePosixPath(p).is_absolute() or ".." in PurePosixPath(p).parts for p in hashes["files"]):
            raise ValueError("Unsafe recovered checksum path")
        with tarfile.open(folder / "remote_outputs.tar.gz") as archive_file:
            if any(m.issym() or m.islnk() for m in archive_file.getmembers()):
                raise ValueError("Recovered outputs must not contain symlinks")
            archive_file.extractall(folder / "recovered", filter="data")
        if any(study.sha(folder / "recovered" / p) != h for p, h in hashes["files"].items()):
            raise ValueError("Recovered file checksum mismatch")
        receipt["outputs_recovered_and_verified"] = True
        receipt["recovery_checksums"] = hashes
    except BaseException as exc:
        receipt["recovery_error_type"] = type(exc).__name__
        receipt["recovery_error"] = str(exc)[:500]
        raise
    finally:
        outcome = rp.delete_and_verify(owned)
        receipt.update(termination_requested_at=study.now(), deletion=outcome, termination_verified=outcome["verified"],
                       finished_at=study.now())
        if not outcome["verified"]:
            receipt["cleanup_requires_attention"] = True
        study.save_json(folder / "launch.json", receipt)
        print(json.dumps({k: receipt.get(k) for k in ("status", "pod_id", "outputs_recovered_and_verified",
                                                      "termination_verified", "recovery_error_type")}), flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "reap", "package-only", "attach"))
    parser.add_argument("--name")
    parser.add_argument("--launcher-pid", type=int)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--deadline-epoch", type=float)
    parser.add_argument("--spend-ceiling-usd", type=float, default=SPEND_CEILING_USD)
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--probe-action", choices=tuple(RUN_HOURS), default="run",
                        help="pod action: run / merge-check (Gate 1, grpo_probe.py), smoke (Gate 2) or short "
                             "(Gate 3, grpo_train.py)")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="short only: the Gate 3 learning rate (default: grpo_train.CONFIG's 1e-5)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="full only: a recovered Gate 3 .../recovered/gate3/trainer/checkpoint-100 folder")
    args = parser.parse_args()
    if args.learning_rate is not None and (args.probe_action != "short" or not 0 < args.learning_rate < 1e-3):
        parser.error("--learning-rate goes with --probe-action short and must be in (0, 1e-3)")
    if (args.probe_action == "full") != (args.resume is not None):
        parser.error("--resume goes with --probe-action full, and full needs it")
    if args.resume is not None:
        args.resume = args.resume.resolve()
        if not ((args.resume / "trainer_state.json").is_file() and (args.resume / "optimizer.pt").is_file()
                and (args.resume.parent.parent / "summary.json").is_file()
                and args.resume.is_relative_to(study.REPO.resolve())):
            parser.error("--resume must be a Gate 3 checkpoint inside the repo, with its optimizer and summary.json")
    if args.action == "attach":  # --receipt <attempt folder>/launch.json of a pod whose launcher died
        result = attach(args.receipt.resolve().parent)
        raise SystemExit(0 if result.get("outputs_recovered_and_verified") and result.get("termination_verified") else 1)
    if args.action == "reap":
        rp.reap(args.name, args.launcher_pid, args.receipt, args.deadline_epoch)
        raise SystemExit(0)
    if args.action == "package-only":
        dest = args.archive or (ATTEMPTS / "dry_inputs.tar.gz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps({k: v for k, v in package_grpo_inputs(dest, args.probe_action, args.resume).items()
                          if k != 'files'}, indent=2))
        raise SystemExit(0)
    result = launch(spend_ceiling_usd=args.spend_ceiling_usd, probe_action=args.probe_action,
                    learning_rate=args.learning_rate, resume=args.resume)
    ok = (
        result.get("status") == "worker_complete_reports_pending"
        and result.get("outputs_recovered_and_verified")
        and result.get("termination_verified")
    )
    raise SystemExit(0 if ok else 1)
