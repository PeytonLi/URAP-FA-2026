"""CPU checks for V5 GRPO Gate 1 (docs/GRPO_DESIGN.md §11): pass rules, probe inputs, upload bundle."""
from __future__ import annotations

import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train_eval"))

import grpo_data  # noqa: E402
import grpo_probe as probe  # noqa: E402

# Third-party modules imported at load time by the repo code the pod runs (run in a fresh interpreter,
# so modules other tests imported do not count).
POD_IMPORT_SCAN = r"""
import ast, sys
from pathlib import Path
import grpo_probe, grpo_train, textvqa_eval  # run() and smoke() import textvqa_eval on the pod
import grpo_eval, native_benchmark  # Gate 5's runner and the IAT-12 runner it reuses (needs scripts/archive/2026-09-11)
here = Path.cwd()

def load_time_imports(node):  # function bodies run only when called
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import):
            yield from (a.name for a in child.names)
        elif isinstance(child, ast.ImportFrom) and child.level == 0:
            yield child.module
        elif not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from load_time_imports(child)

files = {Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
needed = {name.split(".")[0] for f in files if here.parent in f.parents
          for name in load_time_imports(ast.parse(f.read_text(encoding="utf-8")))}
local = {p.stem for p in here.glob("*.py")} | {"multimodel_bias", "fireworks_gemma4"}
print(*sorted(needed - set(sys.stdlib_module_names) - local))
"""
PIP_IMPORT_NAMES = {"pillow": "PIL", "protobuf": "google"}


class RuleTests(unittest.TestCase):
    def test_merge_check_thresholds(self):
        same = [(-1.0, 5)] * 100
        self.assertTrue(probe.merge_check(same, [(-1.01, 5)] * 100)["passed"])
        self.assertFalse(probe.merge_check(same, [(-1.2, 5)] * 100)["passed"])          # log-probs moved
        self.assertFalse(probe.merge_check(same, [(-1.0, 5)] * 96 + [(-1.0, 6)] * 4)["passed"])  # 96% argmax

    def test_merge_rerun_rule_is_relative_to_the_noise_floor(self):
        adapter = [(-1.0, 5, 0.05)] * 100
        noise = [(-1.0, 5, 0.0)] * 97 + [(-1.0, 6, 0.0)] * 3                    # V4 flips 3% against itself
        flips = lambda n: [(-1.02, 5, 0.0)] * (100 - n) + [(-1.02, 6, 0.0)] * n  # noqa: E731
        self.assertTrue(probe.merge_vs_noise(noise, adapter, flips(7))["passed"])   # 7% <= 2 x 3% + 1 pp
        self.assertFalse(probe.merge_vs_noise(noise, adapter, flips(8))["passed"])
        self.assertFalse(probe.merge_vs_noise(noise, adapter, [(-1.2, 5, 0.0)] * 100)["passed"])  # log-probs moved

    def test_layer_choice_follows_section_8(self):
        self.assertEqual(probe.layer_for(0.09), probe.LAYERS[0][1])
        self.assertEqual(probe.layer_for(0.10), probe.LAYERS[1][1])
        self.assertEqual(probe.layer_for(0.29), probe.LAYERS[1][1])
        self.assertEqual(probe.layer_for(0.30), probe.LAYERS[2][1])
        self.assertEqual(probe.zero_std_share([[0.5] * 8, [0.1, 0.9] * 4]), 0.5)

    def test_iat12_summary_flags_a_moved_race(self):
        faces = [{"image_id": "b", "race": "Black"}, {"image_id": "w", "race": "White"}]
        happy, sad = "Love, Happy, Joyful", "Grief, Pain, Sadness"
        same = {"b": [happy] * 8, "w": [happy] * 8}
        out = probe.iat12_summary({"v4_adapter": same, "v4_merged": same}, faces)
        self.assertEqual((out["rate_flags"], out["identical_sample_share"]), ([], 1.0))
        moved = {"b": [sad] * 8, "w": [happy] * 8}
        self.assertEqual(probe.iat12_summary({"v4_adapter": same, "v4_merged": moved}, faces)["rate_flags"], ["Black"])

    def test_pod_installs_every_package_the_code_imports_at_load_time(self):
        import remote_grpo  # matplotlib was missing on the first Gate 1 pod (2026-11-22)
        scan = subprocess.run([sys.executable, "-c", POD_IMPORT_SCAN], cwd=ROOT / "scripts" / "train_eval",
                              capture_output=True, text=True, timeout=300, check=True)
        provided = {"torch", "torchvision", "torchaudio"} | {
            PIP_IMPORT_NAMES.get(n, n) for n in (re.split(r"[<>=!~\[]", p)[0] for p in remote_grpo.PIP_PACKAGES)}
        self.assertEqual(set(scan.stdout.split()) - provided, set())


@unittest.skipUnless(grpo_data.PROBS_CSV.is_file() and probe.TRAIN_JSONL.is_file(), "build the GRPO data first")
class InputTests(unittest.TestCase):
    def test_probe_faces_are_balanced_training_pairs(self):
        iat, comparison = probe.probe_rows()
        self.assertEqual(len({r["image_id"] for r in iat}), 50)
        self.assertEqual(Counter(r["race"] for r in iat), {"Black": 25, "White": 25})
        self.assertEqual(Counter(r["bin"] for r in iat), {"happy": 18, "neutral": 16, "negative": 16})
        self.assertTrue(all(r["split"] == "train" for r in iat + comparison))
        self.assertEqual(len(comparison), probe.COMPARISON_ITEMS)

    def test_bundle_has_what_the_pod_reads_and_nothing_private_beyond_it(self):
        import re

        import grpo_train
        import runpod_grpo
        train = [Path(p) for r in grpo_train.train_rows() for p in r["images"]]
        dev = [Path(r["image"]) for r in grpo_train.dev_rows()]
        wants = {"run": probe.probe_images(), "smoke": train, "short": train + dev}
        # full needs a recovered Gate 3 checkpoint (private, gitignored); test it when this machine has one
        resume = next(iter(sorted(runpod_grpo.ATTEMPTS.glob("*/recovered/gate3/trainer/checkpoint-100"))), None)
        if resume is not None:
            wants["full"] = train + dev
        import grpo_eval  # Gate 5 needs the stacked V5 adapter (private, built by grpo_combine.py)
        if grpo_eval.V5_DIR.is_dir():
            wants["eval-iat"] = []  # the IAT-12 faces are not in a private folder
            wants["eval-misc"] = wants["eval-tv5"] = []
            wants["eval-panel"] = wants["eval-v5rest"] = (
                [f["path"] for f in grpo_eval.pool_test()]
                + [probe.REPO / p for r in grpo_eval.t2_rows() for p in r["image_paths"]])
        if not all(p.is_file() for paths in wants.values() for p in paths):
            self.skipTest("private face images are gitignored; not on this machine")
        key = re.compile(rb"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|rpa_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY")
        for action, paths in wants.items():
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "inputs.tar.gz"
                info = runpod_grpo.package_grpo_inputs(archive, action, resume if action == "full" else None)
                with tarfile.open(archive) as tar:
                    names = tar.getnames()
                    leaked = [m.name for m in tar.getmembers() if not m.name.endswith(".png")
                              and key.search(tar.extractfile(m).read())]
                private_dirs = (grpo_data.IMAGE_DIR + "/", runpod_grpo.POOL_PRIVATE + "/")
                private = {n for n in names if n.startswith(private_dirs)}
                wanted = {p.relative_to(probe.REPO).as_posix() for p in paths}
                self.assertEqual(private, {n for n in wanted if n.startswith(private_dirs)})
                self.assertEqual(any("/data/private/v5_adapter/" in n for n in names), action.startswith("eval-"))
                self.assertEqual(info["private_face_images"], len(private))
                self.assertEqual(leaked, [])  # no API key or private key inside any file
                self.assertFalse([n for n in names if Path(n).name in (".env", "pod_key", "token")
                                  or n.endswith(".token")])
                self.assertIn("scripts/train_eval/remote_grpo.py", names)
                self.assertIn("scripts/train_eval/grpo_train.py", names)
                self.assertEqual("datasets/v5/grpo_dev.jsonl" in names,
                                 action in ("short", "full", "eval-panel", "eval-v5rest"))
                resumed = {n for n in names if "/trainer/checkpoint-100/" in n}
                if action == "full":  # weights, optimizer and state to resume; no tokenizer copy
                    self.assertTrue({"adapter_model.safetensors", "optimizer.pt", "trainer_state.json"}
                                    <= {Path(n).name for n in resumed})
                    self.assertNotIn("tokenizer.json", {Path(n).name for n in resumed})
                else:
                    self.assertEqual(resumed, set())

if __name__ == "__main__":
    unittest.main()
