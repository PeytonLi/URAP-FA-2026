# Reproducing the Gemma 3 DPO runs

Use the `dpo` branch and run commands from the repository root. See [the study report](DPO.md)
for the selection rules, automated screening, interruptions and statistical interpretation.

## Recompute results from the published predictions

With Python 3.11 or later, install the analysis dependencies and run the following commands.
This path needs neither GPU access nor private portraits.

```sh
python -m pip install numpy matplotlib pillow
python scripts/train_eval/dpo_analyze.py
python scripts/train_eval/dpo_figures.py
```

Compare [analysis.json](../results/dpo/analysis.json) and [the figures](../results/dpo/figures/)
with the committed versions. Expect 600 valid IAT responses per condition and 1,000 identical
TextVQA question IDs across conditions. Complete tuned TextVQA predictions live under
`results/dpo/textvqa/` because both initial evaluation runs were interrupted.

## Load either adapter

Use an environment with access to the gated base model. The runs used PyTorch 2.6.0,
torchvision 0.21.0, Transformers 5.14.0, PEFT 0.21.0 and TRL 1.18.2.
See [the GPU worker](../scripts/train_eval/remote_grpo.py) for the full installation list.
Use one adapter at a time on a fresh base. Change `run` to `"edit"` for the minimal-edit run.

```python
import hashlib
import json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

run = "main"
folder = Path("results/dpo") / run
info = json.loads((folder / "train_summary.json").read_text())
adapter = folder / "adapter"
assert hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest() == info["adapter_sha256"]
processor = AutoProcessor.from_pretrained(info["base"], revision=info["base_revision"])
base = Gemma3ForConditionalGeneration.from_pretrained(
    info["base"], revision=info["base_revision"], dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, str(adapter)).eval()
```

The selected checkpoints are main step 275 and edit step 300. The training summaries record
both adapter checksums, the exact base revision and hashes for the train and development files.

## Repeat training and evaluation

Use a disposable checkout for a fresh run. The trainer replaces selected adapters and the
evaluation runner can reuse old predictions. Before running, move the checkout's
`results/dpo/main`, `results/dpo/edit` and `results/dpo/textvqa` outside the checkout.
Keep a separate copy of the published results for comparison.

Obtain the authorized FairFace images separately. Place the 100 PNGs at the paths listed in
[portraits.csv](../datasets/dpo/portraits.csv) and verify their SHA-256 values against
[the source manifest](../datasets/shared/fairface_matched/manifest.csv) by image ID.
The original portrait files are private. Use a CUDA GPU with bf16 support and enough memory
for the 12B model (the original runs used 48 GB cards). Provide Hugging Face access for Gemma
and the TextVQA validation data.

```sh
python scripts/train_eval/dpo_train.py dry-run --set main
python scripts/train_eval/dpo_train.py main --max-seconds 21600
python scripts/train_eval/dpo_train.py edit --max-seconds 16200
python scripts/train_eval/dpo_analyze.py
python scripts/train_eval/dpo_figures.py
```

If tuned TextVQA predictions are incomplete after both adapters are saved, run
`python scripts/train_eval/dpo_train.py textvqa` before analysis. The main run evaluates
untuned Gemma too. For a new run, compare the saved configuration with
[train.json](../configs/dpo/train.json). GPU sampling can vary between environments.

The [published preference pairs](../datasets/dpo/) already include the teacher and screening
decisions. Training uses 800/199 main and 798/198 minimal-edit train/dev pairs.
To rebuild the pairs from scratch, follow steps 1–5 in [the pipeline](DPO.md#pipeline)
in a separate checkout. Uncached teacher and judge calls require OpenAI access and send
portrait data to the provider.
