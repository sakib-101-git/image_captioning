"""Load the exported ONNX models lazily, preprocess photos and generate captions (numpy + ONNX Runtime, no torch).

Decoding (greedy, beam search) follows notebooks/04_bangla_train_evaluate.ipynb, step for step.
Images are only ever held in memory.
"""
import io
import json
import threading
import time
from collections import OrderedDict, namedtuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config
from .config import END, PAD, START, UNK

ort.disable_telemetry_events()          # nothing about this server's use leaves it

try:                                    # HEIC/HEIF photos (iPhone), optional
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

BLOCKED = [PAD, START, UNK]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

Decoder = namedtuple("Decoder", "kind sessions itos max_words")


class ImageError(ValueError):
    """The upload is not an image we can read. `reason` is 'not_image' or 'too_large'."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class ModelUnavailable(LookupError):
    pass


# --------------------------------------------------------------------------- images

def open_image(data):
    """Bytes -> upright RGB PIL image. Validates by decoding, never by file extension."""
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > config.MAX_IMAGE_PIXELS:
            raise ImageError("too_large")
        im.seek(0)                                  # GIF / multi-frame: first frame
        im.load()
        im = ImageOps.exif_transpose(im)            # phone photos are often stored sideways
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError, EOFError):
        raise ImageError("not_image") from None
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return im.convert("RGB")


def preprocess(im):
    """PIL RGB image -> (1, 3, 224, 224) float32, exactly as in training
    (torchvision Resize((224, 224)) on a PIL image is a PIL bilinear resize; then ToTensor and Normalize)."""
    a = np.asarray(im.resize((224, 224), Image.BILINEAR), dtype=np.float32) / np.float32(255)
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None]


# --------------------------------------------------------------------------- loading

_lock = threading.Lock()        # one inference at a time; also guards lazy loading
_cache = {}                     # "encoder" -> session
_decoders = OrderedDict()       # (kind, lang) -> Decoder, least recently used first


def available():
    """{(kind, lang): bool} from the files on disk, without loading anything."""
    has_encoder = (config.MODELS_DIR / config.ONNX_ENCODER).exists()
    return {(k, l): has_encoder and all((config.MODELS_DIR / f).exists() for f in config.onnx_files(k, l))
            for k in config.KINDS for l in config.LANGS}


def _session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = config.NUM_THREADS
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False                                 # give memory back between requests
    so.add_session_config_entry("session.disable_prepacking", "1")  # no second, repacked copy of the weights
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _get_encoder():
    if "encoder" not in _cache:
        _cache["encoder"] = _session(config.MODELS_DIR / config.ONNX_ENCODER)
    return _cache["encoder"]


def _get_decoder(kind, lang):
    """Load on first use; keep at most config.MAX_DECODERS in memory, dropping the least recently used."""
    key = (kind, lang)
    if key in _decoders:
        _decoders.move_to_end(key)
        return _decoders[key]
    files = [config.MODELS_DIR / f for f in config.onnx_files(kind, lang)]
    if not all(f.exists() for f in files):
        raise ModelUnavailable(key)
    while len(_decoders) >= max(1, config.MAX_DECODERS):
        _decoders.popitem(last=False)                   # frees that model's weights before loading the next
    meta = json.loads(files[-1].read_text(encoding="utf-8"))
    _decoders[key] = Decoder(kind, [_session(f) for f in files[:-1]], meta["itos"], meta["max_words"])
    return _decoders[key]


def loaded():
    """What is in memory right now: (kind, lang) pairs, least recently used first."""
    return list(_decoders)


def warm_up(kinds=("transformer",), langs=config.LANGS):
    """Load the encoder and the given decoders (optional; normally loading happens on first request)."""
    with _lock:
        _get_encoder()
        for k in kinds:
            for l in langs:
                if available()[(k, l)]:
                    _get_decoder(k, l)


# --------------------------------------------------------------------------- features

def encode(x):
    """(1, 3, 224, 224) -> grid (49, 2048) for the Transformer, pooled (2048,) for the LSTM."""
    grid, pooled = _get_encoder().run(None, {"pixels": x})
    return grid[0], pooled[0]


# --------------------------------------------------------------------------- decoding (notebook 04)

def to_words(seq, voc):
    out = []
    for i in seq:
        if i == END: break
        if i not in (PAD, START): out.append(voc[i])
    return out


def log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def lstm_init(dec, f):
    """Image vector(s) (B, 2048) -> first LSTM memory (h, c), each (1, B, H)."""
    return tuple(dec.sessions[0].run(None, {"pooled": f}))


def next_scores(dec, words, grid=None, state=None):
    # scores for the next word; LSTM carries a memory (state), the Transformer re-reads all words so far
    if dec.kind == "lstm":
        logits, h, c = dec.sessions[1].run(None, {"word": words[:, -1], "h": state[0], "c": state[1]})
        return logits, (h, c)
    logits, _ = dec.sessions[0].run(None, {"words": words, "grid": grid})
    return logits, None


def greedy_ids(dec, f, max_words):
    """Greedy decoding for one image; returns the word ids after <start>."""
    f = f[None]
    words = np.full((1, 1), START, dtype=np.int64)
    state = lstm_init(dec, f) if dec.kind == "lstm" else None
    for _ in range(max_words + 1):
        logits, state = next_scores(dec, words, f, state)
        logits[:, BLOCKED] = -np.inf
        words = np.concatenate([words, logits.argmax(-1)[:, None].astype(np.int64)], 1)
        if words[0, -1] == END:                 # single image: stop early, same result
            break
    return words[0, 1:].tolist()


def beam_search_ids(dec, f, max_words, k=3):
    """Beam search with length normalisation for one image; returns the best sequence (starts with <start>)."""
    f = f[None]
    if dec.kind == "lstm":
        h, c = lstm_init(dec, f)
    else:
        h = c = None
    beams, done = [([START], 0.0, h, c)], []
    for _ in range(max_words + 1):
        words = np.array([b[0] for b in beams], dtype=np.int64)
        if dec.kind == "lstm":
            state = (np.concatenate([b[2] for b in beams], 1), np.concatenate([b[3] for b in beams], 1))
            logits, (h2, c2) = next_scores(dec, words, state=state)
        else:
            logits, _ = next_scores(dec, words, np.repeat(f, len(beams), 0))
        logits[:, BLOCKED] = -np.inf
        lp = log_softmax(logits)
        top_w = np.argsort(-lp, axis=-1, kind="stable")[:, :k]       # like topk: best first
        cand = []
        for bi, (seq, score, _, _) in enumerate(beams):
            for j in range(k):
                w = int(top_w[bi, j])
                s = score + float(lp[bi, w])
                if w == END:
                    done.append((seq, s))
                else:
                    hh = (h2[:, bi:bi + 1], c2[:, bi:bi + 1]) if dec.kind == "lstm" else (None, None)
                    cand.append((seq + [w], s, *hh))
        if len(done) >= k or not cand:
            break
        beams = sorted(cand, key=lambda b: b[1], reverse=True)[:k]
    if not done:
        done = [(b[0], b[1]) for b in beams]
    return max(done, key=lambda d: d[1] / len(d[0]))[0]


def attention_maps(dec, word_ids, grid):
    """Last decoder layer's cross-attention for each generated word: n lists of 49 floats in 0..1."""
    if not word_ids:
        return []
    words = np.array([[START] + word_ids], dtype=np.int64)
    _, attn = dec.sessions[0].run(None, {"words": words, "grid": grid[None]})   # (1, n+1, 49); row t predicts word t+1
    maps = attn[0, : len(word_ids)]
    maps = maps / np.maximum(maps.max(axis=1, keepdims=True), 1e-12)
    return [[round(float(v), 4) for v in row] for row in maps]


# --------------------------------------------------------------------------- public entry point

def caption(im, langs=("en", "bn"), kind="transformer", attention=False, method="beam"):
    """Caption one PIL RGB image.

    Returns {"captions": {lang: str}, "attention": {lang: {"words", "maps"}}, "ms": int}.
    Raises ModelUnavailable if a requested (kind, lang) has no exported weights.
    """
    missing = [l for l in langs if not available()[(kind, l)]]
    if missing:
        raise ModelUnavailable((kind, missing[0]))
    with _lock:
        t0 = time.perf_counter()
        grid, pooled = encode(preprocess(im))
        captions, attn = {}, {}
        for lang in langs:
            dec = _get_decoder(kind, lang)
            f = pooled if kind == "lstm" else grid
            if method == "greedy":
                ids = greedy_ids(dec, f, dec.max_words)
            else:
                ids = beam_search_ids(dec, f, dec.max_words, k=config.BEAM_SIZE)
            ids = [i for i in ids if i not in (PAD, START)]
            ids = ids[: ids.index(END)] if END in ids else ids
            words = to_words(ids, dec.itos)
            captions[lang] = " ".join(words)
            if attention and kind == "transformer":
                attn[lang] = {"words": words, "maps": attention_maps(dec, ids, grid)}
        ms = round((time.perf_counter() - t0) * 1000)
    out = {"captions": captions, "ms": ms}
    if attention and kind == "transformer":
        out["attention"] = attn
    return out
