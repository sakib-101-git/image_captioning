# Image for the web app (Render free plan, or any Docker host). Build context: app/
#   docker build -t bilingual-captions app
#
# The model files are not in git. The first stage downloads them from the Hugging Face Hub,
# pinned to one commit, so every build gets exactly the same models. Torch is not installed:
# the models run with ONNX Runtime (see captioner/inference.py).

FROM python:3.14-slim AS weights
ARG MODEL_REPO=hugSakib/bilingual-captions-onnx
# Full 40-character commit sha of MODEL_REPO (README: "Deploy", step 2).
ARG MODEL_REVISION=707a7b758df4c7161692a9566cf9302bb89afc7d
RUN pip install --no-cache-dir huggingface_hub==2.4.0
RUN if [ "${#MODEL_REVISION}" -ne 40 ]; then \
        echo "MODEL_REVISION must be the full 40-character commit sha of $MODEL_REPO" >&2; exit 1; fi \
 && HF_HUB_DISABLE_TELEMETRY=1 hf download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir /weights \
        --include "*.onnx" --include "*.json" \
 && hf cache verify "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir /weights

FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CAPTION_THREADS=1 \
    ORT_DISABLE_TELEMETRY=1 \
    PORT=10000
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=weights /weights/*.onnx /weights/*.json /app/models/
COPY . .
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin web
USER web
EXPOSE 10000
# One worker (one copy of the models in memory); threads keep the page responsive during a caption.
CMD exec gunicorn --bind "0.0.0.0:${PORT}" --workers 1 --threads 4 --timeout 120 "app:create_app()"
