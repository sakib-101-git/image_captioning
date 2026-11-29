"""Load the exported models once, preprocess photos and generate captions.

Decoding (greedy, beam search) follows notebooks/04_bangla_train_evaluate.ipynb.
Images are only ever held in memory.
"""
import io
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from . import config
from .models import END, PAD, START, UNK, build

try:                                    # HEIC/HEIF photos (iPhone), optional
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

DEVICE = "cpu"
BLOCKED = [PAD, START, UNK]

TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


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
    """PIL RGB image -> (1, 3, 224, 224) tensor, exactly as in training."""
    return TFM(im).unsqueeze(0)


# --------------------------------------------------------------------------- loading

_lock = threading.Lock()        # one inference at a time; also guards lazy loading
_cache = {}


def available():
    """{(kind, lang): bool} from the files on disk, without loading anything."""
    has_encoder = (config.MODELS_DIR / config.ENCODER_FILE).exists()
    return {(k, l): has_encoder and (config.MODELS_DIR / config.model_file(k, l)).exists()
            for k in config.KINDS for l in config.LANGS}


def _setup_torch():
    if "_torch" not in _cache:
        torch.set_num_threads(config.NUM_THREADS)
        _cache["_torch"] = True


def _to_float32(state):
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}


def _get_encoder():
    if "encoder" not in _cache:
        _setup_torch()
        resnet = torchvision.models.resnet50(weights=None)
        encoder = nn.Sequential(*list(resnet.children())[:-2])
        state = torch.load(config.MODELS_DIR / config.ENCODER_FILE, map_location=DEVICE, weights_only=True)
        encoder.load_state_dict(_to_float32(state))
        encoder.eval().requires_grad_(False)
        _cache["encoder"] = encoder
    return _cache["encoder"]


def _get_decoder(kind, lang):
    key = (kind, lang)
    if key not in _cache:
        path = config.MODELS_DIR / config.model_file(kind, lang)
        if not path.exists():
            raise ModelUnavailable(key)
        _setup_torch()
        ck = torch.load(path, map_location=DEVICE, weights_only=True)
        model = build(ck["kind"], len(ck["itos"]), ck["cfg"])
        model.load_state_dict(_to_float32(ck["model"]))
        model.eval().requires_grad_(False)
        _cache[key] = (model, ck["itos"], ck["max_words"])
    return _cache[key]


def warm_up(kinds=config.KINDS, langs=config.LANGS):
    """Load everything that exists (optional; normally loading happens on first request)."""
    with _lock:
        _get_encoder()
        for k in kinds:
            for l in langs:
                if available()[(k, l)]:
                    _get_decoder(k, l)


# --------------------------------------------------------------------------- features

@torch.inference_mode()
def encode(x):
    """(1, 3, 224, 224) -> grid (49, 2048) for the Transformer, pooled (2048,) for the LSTM."""
    fmap = _get_encoder()(x)                    # (1, 2048, 7, 7)
    g = fmap.flatten(2).transpose(1, 2)         # (1, 49, 2048)
    return g[0], g.mean(dim=1)[0]


# --------------------------------------------------------------------------- decoding (notebook 04)

def to_words(seq, voc):
    out = []
    for i in seq:
        if i == END: break
        if i not in (PAD, START): out.append(voc[i])
    return out


def next_scores(model, kind, words, mem, state=None):
    # scores for the next word; LSTM carries a memory (state), the Transformer re-reads all words so far
    if kind == "lstm":
        logits, state = model.step(words[:, -1], state)
        return logits, state
    logits, _ = model.decode(words, mem)
    return logits[:, -1], None


@torch.inference_mode()
def greedy_ids(model, kind, f, max_words):
    """Greedy decoding for one image; returns the word ids after <start>."""
    f = f.unsqueeze(0).to(DEVICE)
    words = torch.full((len(f), 1), START, device=DEVICE)
    mem, state = (None, model.init_state(f)) if kind == "lstm" else (model.encode_image(f), None)
    for _ in range(max_words + 1):
        logits, state = next_scores(model, kind, words, mem, state)
        logits[:, BLOCKED] = -float("inf")
        words = torch.cat([words, logits.argmax(-1, keepdim=True)], 1)
        if words[0, -1].item() == END:          # single image: stop early, same result
            break
    return words[0, 1:].tolist()


@torch.inference_mode()
def beam_search_ids(model, kind, f, max_words, k=3):
    """Beam search with length normalisation for one image; returns the best sequence (starts with <start>)."""
    f = f.unsqueeze(0).to(DEVICE)
    if kind == "lstm":
        h, c = model.init_state(f); mem = None
    else:
        mem = model.encode_image(f); h = c = None
    beams, done = [([START], 0.0, h, c)], []
    for _ in range(max_words + 1):
        words = torch.tensor([b[0] for b in beams], device=DEVICE)
        if kind == "lstm":
            state = (torch.cat([b[2] for b in beams], 1), torch.cat([b[3] for b in beams], 1))
            logits, (h2, c2) = model.step(words[:, -1], state)
        else:
            logits, _ = model.decode(words, mem.expand(len(beams), -1, -1)); logits = logits[:, -1]
        logits[:, BLOCKED] = -float("inf")
        top_lp, top_w = F.log_softmax(logits, -1).topk(k, -1)
        cand = []
        for bi, (seq, score, _, _) in enumerate(beams):
            for j in range(k):
                w, s = top_w[bi, j].item(), score + top_lp[bi, j].item()
                if w == END:
                    done.append((seq, s))
                else:
                    hh = (h2[:, bi:bi + 1], c2[:, bi:bi + 1]) if kind == "lstm" else (None, None)
                    cand.append((seq + [w], s, *hh))
        if len(done) >= k or not cand:
            break
        beams = sorted(cand, key=lambda b: b[1], reverse=True)[:k]
    if not done:
        done = [(b[0], b[1]) for b in beams]
    return max(done, key=lambda d: d[1] / len(d[0]))[0]


@torch.inference_mode()
def attention_maps(model, word_ids, grid):
    """Last decoder layer's cross-attention for each generated word: n lists of 49 floats in 0..1."""
    if not word_ids:
        return []
    regions = model.encode_image(grid.unsqueeze(0))
    words = torch.tensor([[START] + word_ids], device=DEVICE)
    _, attn = model.decode(words, regions, want_attn=True)       # (1, n+1, 49); row t predicts word t+1
    maps = attn[0, : len(word_ids)]
    maps = maps / maps.max(dim=1, keepdim=True).values.clamp_min(1e-12)
    return [[round(v, 4) for v in row] for row in maps.tolist()]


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
            model, itos, max_words = _get_decoder(kind, lang)
            f = pooled if kind == "lstm" else grid
            if method == "greedy":
                ids = greedy_ids(model, kind, f, max_words)
            else:
                ids = beam_search_ids(model, kind, f, max_words, k=config.BEAM_SIZE)
            ids = [i for i in ids if i not in (PAD, START)]
            ids = ids[: ids.index(END)] if END in ids else ids
            words = to_words(ids, itos)
            captions[lang] = " ".join(words)
            if attention and kind == "transformer":
                attn[lang] = {"words": words, "maps": attention_maps(model, ids, grid)}
        ms = round((time.perf_counter() - t0) * 1000)
    out = {"captions": captions, "ms": ms}
    if attention and kind == "transformer":
        out["attention"] = attn
    return out
