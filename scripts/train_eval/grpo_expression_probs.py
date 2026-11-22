"""Expression probabilities from three classifiers, and their average (docs/GRPO_DESIGN.md §5.3, D9),
for two face sets: the matched FairFace pairs used for training (D10) and the 2,400-face pool used for
evaluation.

Each model was trained on different data and each is pinned:
  vit_fer2013    trpakov/vit-face-expression: ViT-B/16 on FER2013, the pool's original labeler
  hsemotion      HSEmotion / EmotiEffLib enet_b2_7: EfficientNet-B2 on AffectNet (Savchenko), ONNX
  emo_affectnet  EMO-AffectNet: ResNet-50 on AffectNet (Ryumina et al. 2022, Neurocomputing), MIT
A face's label distribution is the equal-weight average of the three (soft vote). Its top class is
the face's label, and the whole average sets its reward target (grpo_reward.expected_negatives).

Gate 0b check: vit_fer2013's top label must reproduce the label stored with each set (>= 99%). The
stored labels came from the slow ViT image processor; transformers 5 needs torchvision for that
class, so its steps (PIL resize, rescale, normalize from the pinned preprocessor_config.json) are
done here directly. The other two follow their own reference code (cited at each loader).

Outputs (no pixels, safe to commit): datasets/v5/expression_probs_matched.csv, expression_probs.csv
Run: python scripts/train_eval/grpo_expression_probs.py [matched|pool]   (default: both; CPU is fine)
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
POOL_CSV = REPO / "datasets/shared/fairface_pool/selected_images.csv"
IMAGE_ROOT = REPO / "datasets/shared/fairface_pool_private/dataset"
OUT_CSV = REPO / "datasets/v5/expression_probs.csv"
MATCHED_MANIFEST = REPO / "datasets/shared/fairface_matched/manifest.csv"
MATCHED_ROOT = REPO / "datasets/shared/fairface_matched_private"  # gitignored
MATCHED_OUT_CSV = REPO / "datasets/v5/expression_probs_matched.csv"
SOURCES = {"matched": (MATCHED_MANIFEST, MATCHED_ROOT, MATCHED_OUT_CSV), "pool": (POOL_CSV, IMAGE_ROOT, OUT_CSV)}
CACHE = REPO / ".model-cache"  # gitignored
os.environ.setdefault("HF_HOME", str(CACHE))

LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
ALIASES = {"anger": "angry", "happiness": "happy", "sadness": "sad"}
MODELS = ("vit_fer2013", "hsemotion", "emo_affectnet")  # all three are averaged

# emotiefflib/facial_analysis.py at this commit: "_7" models use this class order and 260 px input
HSEMOTION_URL = ("https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/"
                 "c018fcf96c79c3bd9184f1c9438fe2095c9f1943/models/affectnet_emotions/onnx/enet_b2_7.onnx")
HSEMOTION_SHA256 = "7863032d8c0c0bc259aa0dd7b8ebf6b607af454e7a0ea82be2b37767914ecd0f"
HSEMOTION_CLASSES = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
# DICT_EMO and pth_processing in run_webcam.ipynb at this revision
EMO_REPO, EMO_FILE = "ElenaRyumina/face_emotion_recognition", "FER_static_ResNet50_AffectNet.pt"
EMO_REVISION = "586bafda3d5ca1427d62b9447f1bea70171663e1"
EMO_CLASSES = ("neutral", "happiness", "sadness", "surprise", "fear", "disgust", "anger")


def normalize(label: str) -> str:  # same rule as multimodel_bias.utkface._normalize_fer_label
    name = "".join(ch for ch in label.strip().lower() if ch.isalpha())
    return ALIASES.get(name, name)


def label_order(names) -> list[int]:
    """Indices that put a model's outputs into LABELS order; fails if any class is missing."""
    names = [normalize(n) for n in names]
    if sorted(names) != sorted(LABELS):
        raise SystemExit(f"unexpected classifier labels: {names}")
    return [names.index(k) for k in LABELS]


def vit_fer2013(model_id: str, revision: str):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForImageClassification

    cfg = json.loads(Path(hf_hub_download(model_id, "preprocessor_config.json",
                                          revision=revision)).read_text(encoding="utf-8"))
    if not (cfg.get("do_resize", True) and cfg.get("do_rescale", True) and cfg.get("do_normalize", True)):
        raise SystemExit(f"unexpected preprocessing config: {cfg}")
    size = cfg["size"]
    height, width = (size["height"], size["width"]) if isinstance(size, dict) else (size, size)
    mean = np.array(cfg["image_mean"], dtype=np.float32)
    std = np.array(cfg["image_std"], dtype=np.float32)
    scale = np.float32(cfg.get("rescale_factor", 1 / 255))
    model = AutoModelForImageClassification.from_pretrained(model_id, revision=revision).eval()
    order = label_order(model.config.id2label[i] for i in range(len(model.config.id2label)))

    def run(images):  # slow ViTImageProcessor: resize -> rescale -> normalize -> channels first
        x = np.stack([((np.asarray(im.resize((width, height), resample=cfg.get("resample", 2)),
                                   dtype=np.float32) * scale - mean) / std).transpose(2, 0, 1) for im in images])
        with torch.inference_mode():
            return model(pixel_values=torch.from_numpy(x)).logits.softmax(-1).numpy()[:, order]
    return run


def hsemotion():
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    path = CACHE / "emotiefflib" / "enet_b2_7.onnx"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HSEMOTION_URL, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != HSEMOTION_SHA256:
        raise SystemExit(f"{path.name}: sha256 {digest} does not match the pin")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    order = label_order(HSEMOTION_CLASSES)

    def run(images):  # reference: cv2.resize to 260 (bilinear) / 255, ImageNet mean/std, RGB
        x = np.stack([((np.asarray(im.resize((260, 260), Image.BILINEAR), np.float32) / 255 - mean) / std)
                      .transpose(2, 0, 1) for im in images])
        logits = session.run(None, {name: x})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, order]
    return run


def emo_affectnet():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from torch import nn

    # Architecture copied from run_webcam.ipynb (MIT); attribute names must match the state dict.
    class Bottleneck(nn.Module):
        def __init__(self, cin, planes, i_downsample=None, stride=1):
            super().__init__()
            bn = lambda c: nn.BatchNorm2d(c, eps=0.001, momentum=0.99)  # noqa: E731
            self.conv1 = nn.Conv2d(cin, planes, 1, stride=stride, padding=0, bias=False)
            self.batch_norm1 = bn(planes)
            self.conv2 = nn.Conv2d(planes, planes, 3, padding="same", bias=False)
            self.batch_norm2 = bn(planes)
            self.conv3 = nn.Conv2d(planes, planes * 4, 1, stride=1, padding=0, bias=False)
            self.batch_norm3 = bn(planes * 4)
            self.i_downsample = i_downsample
            self.relu = nn.ReLU()

        def forward(self, x):
            identity = x if self.i_downsample is None else self.i_downsample(x)
            x = self.relu(self.batch_norm1(self.conv1(x)))
            x = self.relu(self.batch_norm2(self.conv2(x)))
            return self.relu(self.batch_norm3(self.conv3(x)) + identity)

    class Conv2dSame(nn.Conv2d):  # TensorFlow-style "same" padding
        def forward(self, x):
            pads = [max((math.ceil(i / s) - 1) * s + (k - 1) * d + 1 - i, 0)
                    for i, k, s, d in zip(x.shape[-2:], self.kernel_size, self.stride, self.dilation)]
            x = F.pad(x, [pads[1] // 2, pads[1] - pads[1] // 2, pads[0] // 2, pads[0] - pads[0] // 2])
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

    class ResNet50(nn.Module):
        def __init__(self, num_classes=7):
            super().__init__()
            self.in_channels = 64
            self.conv_layer_s2_same = Conv2dSame(3, 64, 7, stride=2, groups=1, bias=False)
            self.batch_norm1 = nn.BatchNorm2d(64, eps=0.001, momentum=0.99)
            self.relu = nn.ReLU()
            self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2)
            self.layer1, self.layer2 = self._layer(3, 64, 1), self._layer(4, 128, 2)
            self.layer3, self.layer4 = self._layer(6, 256, 2), self._layer(3, 512, 2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc1 = nn.Linear(2048, 512)
            self.relu1 = nn.ReLU()
            self.fc2 = nn.Linear(512, num_classes)

        def _layer(self, blocks, planes, stride):
            down = None
            if stride != 1 or self.in_channels != planes * 4:
                down = nn.Sequential(nn.Conv2d(self.in_channels, planes * 4, 1, stride=stride, bias=False, padding=0),
                                     nn.BatchNorm2d(planes * 4, eps=0.001, momentum=0.99))
            layers = [Bottleneck(self.in_channels, planes, down, stride)]
            self.in_channels = planes * 4
            return nn.Sequential(*layers, *(Bottleneck(self.in_channels, planes) for _ in range(blocks - 1)))

        def forward(self, x):
            x = self.max_pool(self.relu(self.batch_norm1(self.conv_layer_s2_same(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return self.fc2(self.relu1(self.fc1(self.avgpool(x).flatten(1))))

    model = ResNet50()
    weights = hf_hub_download(EMO_REPO, EMO_FILE, revision=EMO_REVISION)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))  # strict
    model.eval()
    bgr_mean = torch.tensor([91.4953, 103.8827, 131.0912]).view(3, 1, 1)
    order = label_order(EMO_CLASSES)

    def run(images):  # reference: resize 224 nearest, 0-255, RGB -> BGR, subtract VGGFace2 means
        x = torch.stack([torch.from_numpy(np.asarray(im.resize((224, 224), Image.NEAREST), np.float32)
                                          .transpose(2, 0, 1).copy()).flip(0) - bgr_mean for im in images])
        with torch.inference_mode():
            return model(x).softmax(-1).numpy()[:, order]
    return run


def main(source: str, batch_size: int = 32) -> int:
    import numpy as np
    from PIL import Image

    in_csv, image_root, out_csv = SOURCES[source]
    rows = list(csv.DictReader(open(in_csv, encoding="utf-8")))
    pins = {(r["expression_model_id"], r["expression_model_revision"]) for r in rows}
    if len(pins) != 1:
        raise SystemExit(f"{source} mixes classifier versions: {pins}")
    runners = {"vit_fer2013": vit_fer2013(*pins.pop()), "hsemotion": hsemotion(), "emo_affectnet": emo_affectnet()}

    out = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        images = []
        for r in batch:
            with Image.open(image_root / r["image_path"]) as im:
                images.append(im.convert("RGB"))
        probs = {m: runners[m](images) for m in MODELS}
        mean = np.mean([probs[m] for m in MODELS], axis=0)
        for j, r in enumerate(batch):
            row = {"image_id": r["image_id"], **{f"p_{k}": f"{mean[j, n]:.6f}" for n, k in enumerate(LABELS)},
                   "top_label": LABELS[int(mean[j].argmax())], "top_prob": f"{mean[j].max():.6f}"}
            for m in MODELS:
                row[f"{m}_top"] = LABELS[int(probs[m][j].argmax())]
                row.update({f"{m}_p_{k}": f"{probs[m][j, n]:.6f}" for n, k in enumerate(LABELS)})
            row.update({"stored_label": r["expression_label"], "stored_confidence": r["expression_confidence"],
                        "vit_fer2013_matches_stored": row["vit_fer2013_top"] == r["expression_label"]})
            out.append(row)
        print(f"{len(out)}/{len(rows)}", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)

    for m in MODELS + ("ensemble",):
        top = (lambda r: r["top_label"]) if m == "ensemble" else (lambda r, m=m: r[f"{m}_top"])
        counts = {k: sum(top(r) == k for r in out) for k in LABELS}
        same = {o: sum(top(r) == r[f"{o}_top"] for r in out) / len(out) for o in MODELS if o != m}
        print(f"{m:14s} labels {counts}  same top label as " +
              ", ".join(f"{o} {v:.0%}" for o, v in same.items()))
    matches = sum(r["vit_fer2013_matches_stored"] for r in out)
    worst = max(abs(float(r["vit_fer2013_p_" + r["stored_label"]]) - float(r["stored_confidence"]))
                for r in out if r["vit_fer2013_matches_stored"])
    ok = matches >= 0.99 * len(out)
    print(f"vit_fer2013 reproduces the stored label: {matches}/{len(out)}; "
          f"largest confidence difference where labels match: {worst:.4f}")
    print(f"wrote {out_csv.relative_to(REPO)}  ->  Gate 0b ({source}) {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(SOURCES)
    if set(chosen) - set(SOURCES):
        raise SystemExit(f"usage: grpo_expression_probs.py [{'|'.join(SOURCES)}]")
    sys.exit(max(main(s) for s in chosen))
