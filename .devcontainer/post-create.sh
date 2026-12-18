#!/usr/bin/env bash
# Runs once when the codespace is created (postCreateCommand), from the repository root.
# Does what app/Dockerfile does: install the server packages (no torch) and download the ONNX
# models from the Hugging Face Hub at the commit pinned in the Dockerfile, into app/models.
set -euo pipefail

MODEL_REPO=$(sed -n 's/^ARG MODEL_REPO=//p' app/Dockerfile)
MODEL_REVISION=$(sed -n 's/^ARG MODEL_REVISION=//p' app/Dockerfile)

python -m pip install --no-cache-dir -r app/requirements.txt huggingface_hub==2.4.0

if [ "${#MODEL_REVISION}" -ne 40 ]; then
    echo "MODEL_REVISION in app/Dockerfile must be the full 40-character commit sha of $MODEL_REPO" >&2
    exit 1
fi
export HF_HUB_DISABLE_TELEMETRY=1
hf download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir app/models \
    --include "*.onnx" --include "*.json"
hf cache verify "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir app/models
