"""Paths, limits and defaults. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent


def _env(name, default, cast=str):
    value = os.environ.get(name)
    return cast(value) if value not in (None, "") else default


MODELS_DIR = Path(_env("CAPTION_MODELS_DIR", str(APP_DIR / "models")))
SAMPLES_DIR = Path(_env("CAPTION_SAMPLES_DIR", str(APP_DIR / "static" / "samples")))

MAX_CONTENT_LENGTH = _env("CAPTION_MAX_UPLOAD_MB", 10, int) * 1024 * 1024
MAX_IMAGE_PIXELS = _env("CAPTION_MAX_IMAGE_PIXELS", 40_000_000, int)   # guards against decompression bombs

BEAM_SIZE = _env("CAPTION_BEAM_SIZE", 3, int)
NUM_THREADS = _env("CAPTION_THREADS", min(4, os.cpu_count() or 1), int)

KINDS = ("transformer", "lstm")
LANGS = ("en", "bn")
ENCODER_FILE = "encoder_resnet50.pt"


def model_file(kind, lang):
    return f"{kind}_{lang}.pt"


# ONNX files the server loads (written by scripts/export_models.py from the .pt files above)
PAD, START, END, UNK = 0, 1, 2, 3          # token ids; the same in every vocabulary
ONNX_ENCODER = "encoder.onnx"


def onnx_files(kind, lang):
    """Every file one decoder needs: its graph(s) plus a .json with the vocabulary and max_words."""
    graphs = [f"lstm_{lang}_init.onnx", f"lstm_{lang}_step.onnx"] if kind == "lstm" else [f"{kind}_{lang}.onnx"]
    return graphs + [f"{kind}_{lang}.json"]
