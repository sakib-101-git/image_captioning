# Web app: Bilingual Image Caption Generation

A Flask app that describes a photo in English and Bangla. The trained models run with
ONNX Runtime, so the server does not need PyTorch.

## Run locally

From the repository root:

```bash
source .venv/bin/activate
pip install -r app/requirements-dev.txt        # server packages + torch/onnx for exporting + pytest

cd app
python scripts/export_models.py --src ../checkpoints --dst models   # checkpoints -> .pt -> .onnx
flask --app app run --debug                                          # http://127.0.0.1:5000
pytest -q
```

`requirements.txt` is what the server installs (no torch). `requirements-dev.txt` adds what
the export script and the tests need. If the `.pt` files in `models/` are already there,
`python scripts/export_models.py --onnx-only --dst models` redoes only the ONNX step.

Settings are environment variables (see `captioner/config.py`), for example `CAPTION_THREADS`
(CPU threads per model run) and `CAPTION_MAX_DECODERS` (decoders kept in memory, default 2).

## Deploy (Render, free plan)

The model files (about 281 MB) are not in git. They live in a public Hugging Face model repository,
`hugSakib/bilingual-captions-onnx`, and the Docker build downloads them, pinned to one commit.
The free plan has 512 MB of memory and 0.1 CPU; the app peaks at about 420 MB there.

### 1. Export the models

```bash
cd app
python scripts/export_models.py --src ../checkpoints --dst models
```

### 2. Publish the models on the Hugging Face Hub

Run these from `app/`. You need a Hugging Face access token with write permission
(huggingface.co/settings/tokens).

```bash
pip install "huggingface_hub==2.4.0"            # provides the hf command
hf auth login
hf repos create hugSakib/bilingual-captions-onnx --type model --public --exist-ok
hf upload hugSakib/bilingual-captions-onnx models . --include "*.onnx" --include "*.json" \
    --commit-message "Upload ONNX models"
hf upload hugSakib/bilingual-captions-onnx hub/README.md README.md --commit-message "Add model card"
hf models info hugSakib/bilingual-captions-onnx --format json \
    | python -c "import json, sys; print(json.load(sys.stdin)['sha'])"
```

The last command prints the commit sha (40 characters). Check the repository page shows the
model card and 12 model files: 7 `.onnx` files, 4 vocabulary `.json` files and `metrics.json`.

### 3. Pin that commit in the Dockerfile

In `app/Dockerfile`, replace `REPLACE_WITH_COMMIT_SHA` with the sha from step 2 and commit.
The build stops with a clear message if the sha is missing or short.

### 4. Optional: try the image locally with the same limits as Render

```bash
docker build -t bilingual-captions app
docker run --rm --memory=512m --memory-swap=512m --cpus=0.1 -p 8000:10000 bilingual-captions
# open http://127.0.0.1:8000
```

### 5. Create the service on Render

1. Push the repository to GitHub.
2. On render.com: **New > Blueprint**, pick the repository. Render reads `render.yaml` from the
   repository root: one free Docker web service in Singapore, built from `app/Dockerfile`,
   health check `/healthz`.
3. Apply. The first build takes a few minutes (it downloads the models).

What to expect on the free plan: the service sleeps after 15 minutes without visitors, and the
next visit waits about a minute while it wakes. After that, a caption in both languages with
"where it looked" takes about 3 to 4 seconds (0.1 CPU); the very first one after waking takes
about 6 seconds because it loads the models.

### Updating the models later

Export again, repeat step 2 (upload), put the new sha in the Dockerfile (step 3) and push.
