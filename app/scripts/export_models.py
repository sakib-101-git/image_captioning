"""Export trained checkpoints to the ONNX files the web app loads.

    python scripts/export_models.py --src ../checkpoints --dst models
    python scripts/export_models.py --onnx-only --dst models     # only redo step 2 from the .pt files

Step 1, checkpoints -> small float16 .pt files (the source of truth for step 2):
Reads   <src>/{kind}_{lang}_best.pt     (*_last.pt files are ignored)
        <src>/results_*.csv             test scores written by the notebooks (whichever exist)
Writes  <dst>/{kind}_{lang}.pt          {"kind", "lang", "cfg", "itos", "max_words", "model"}  float16
        <dst>/encoder_resnet50.pt       ResNet-50 IMAGENET1K_V1 without avgpool/fc, float16
        <dst>/metrics.json              beam-search BLEU-4, ROUGE-L, CIDEr per model and language

Step 2, .pt -> ONNX (float32, the float16 weights cast up exactly as the torch app did):
Writes  <dst>/encoder.onnx              photo (1, 3, 224, 224) -> grid (1, 49, 2048), pooled (1, 2048)
        <dst>/transformer_{lang}.onnx   words (B, T), grid (B, 49, 2048) -> next-word logits (B, V),
                                        last layer cross-attention (B, T, 49)
        <dst>/lstm_{lang}_init.onnx     pooled (B, 2048) -> h, c (1, B, H)
        <dst>/lstm_{lang}_step.onnx     word (B,), h, c -> logits (B, V), h, c
        <dst>/{kind}_{lang}.json        {"kind", "lang", "itos", "max_words"}

Every model is rebuilt and loaded with strict=True before it is written, so a checkpoint that
does not match the architecture fails here and not in the app, and every ONNX graph is run with
ONNX Runtime and compared with torch before it is kept. Re-run after (re)training.
Needs torch, onnx, onnxscript and onnxruntime (requirements-dev.txt); the server needs none but onnxruntime.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from captioner import config                      # noqa: E402
from captioner.models import build                # noqa: E402

ARCH_KEYS = {"lstm": ("embed_dim", "hidden_dim", "dropout"),
             "transformer": ("d_model", "n_heads", "n_layers", "ff_dim", "dropout")}
NAME = re.compile(r"^(lstm|transformer)_([a-z]{2})_best\.pt$")
RESULTS = re.compile(r"^results_(?:(lstm|transformer)_)?(en|bn)\.csv$")   # not results_en_vs_bn.csv
ROWS = {"transformer beam 3": "transformer", "lstm beam 3": "lstm", "nearest neighbour": "nearest"}
COLUMNS = {"BLEU-4": "bleu4", "ROUGE-L": "rougeL", "CIDEr": "cider"}
TEST_PHOTOS = 1000      # size of the Flickr8k test split used in notebooks 02 to 04
PT_ENCODER = "encoder_resnet50.pt"


def pt_file(kind, lang):
    return f"{kind}_{lang}.pt"


def full(state):
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}


def half(state):
    return {k: v.half() if v.is_floating_point() else v for k, v in state.items()}


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)                             # a running app never sees a half-written file


def export_decoder(src, dst_dir):
    kind_from_name, lang_from_name = NAME.match(src.name).groups()
    ck = torch.load(src, map_location="cpu", weights_only=True)
    # older (English) checkpoints have no "kind"; infer it from cfg like the notebook's load_model
    kind = ck.get("kind") or ("lstm" if "embed_dim" in ck["cfg"] else "transformer")
    lang = ck.get("lang") or lang_from_name
    if (kind, lang) != (kind_from_name, lang_from_name):
        raise SystemExit(f"{src.name}: file name says {kind_from_name}/{lang_from_name}, checkpoint says {kind}/{lang}")

    cfg = {k: ck["cfg"][k] for k in ARCH_KEYS[kind]}
    model = build(kind, len(ck["itos"]), cfg)
    model.load_state_dict(ck["model"], strict=True)          # proves the weights fit the architecture

    out = dst_dir / pt_file(kind, lang)
    save_atomic({"kind": kind, "lang": lang, "cfg": cfg, "itos": list(ck["itos"]),
                 "max_words": int(ck["max_words"]), "model": half(model.state_dict())}, out)
    epoch = ck.get("epoch", "?")
    val = f"{ck['val_loss']:.4f}" if "val_loss" in ck else "?"
    print(f"  {out.name:20s} epoch {epoch!s:>3} | val_loss {val} | vocab {len(ck['itos']):5d} | "
          f"max_words {ck['max_words']:2d} | {out.stat().st_size / 1e6:5.1f} MB   <- {src.name}")
    return kind, lang


def export_encoder(dst_dir, force):
    out = dst_dir / PT_ENCODER
    if out.exists() and not force:
        print(f"  {out.name:20s} already there ({out.stat().st_size / 1e6:.1f} MB), use --force-encoder to redo")
        return
    resnet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    encoder = nn.Sequential(*list(resnet.children())[:-2])  # drop avgpool + fc, exactly as notebook 01
    save_atomic(half(encoder.state_dict()), out)
    print(f"  {out.name:20s} ResNet-50 IMAGENET1K_V1 | {out.stat().st_size / 1e6:5.1f} MB")


def export_metrics(src_dir, dst_dir):
    """Collect beam-search scores from results_*.csv into metrics.json (only rows that exist)."""
    rows = {}
    for path in sorted(src_dir.glob("results_*.csv")):
        m = RESULTS.match(path.name)
        if not m:
            continue
        lang = m.group(2)
        with open(path, newline="", encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                name = (rec.get("") or next(iter(rec.values()))).strip().lower()
                model = ROWS.get(name)
                if model is None:
                    continue
                try:
                    scores = {key: round(float(rec[col]), 3) for col, key in COLUMNS.items()}
                except (KeyError, TypeError, ValueError):
                    print(f"  {path.name}: '{name}' has missing scores, skipped")
                    continue
                rows[(model, lang)] = {"model": model, "lang": lang, **scores, "source": path.name}
    if not rows:
        print("  metrics.json        no results_*.csv found, not written")
        return
    order = [("transformer", "en"), ("lstm", "en"), ("transformer", "bn"), ("lstm", "bn"), ("nearest", "en"), ("nearest", "bn")]
    data = {"test_photos": TEST_PHOTOS, "decoding": "beam 3",
            "rows": [rows[k] for k in order if k in rows]}
    out = dst_dir / "metrics.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    have = ", ".join(f"{r['model']}/{r['lang']} {r['cider']:.3f}" for r in data["rows"])
    print(f"  metrics.json        CIDEr: {have}")


# --------------------------------------------------------------------------- step 2: ONNX

class _Encoder(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk

    def forward(self, x):
        g = self.trunk(x).flatten(2).transpose(1, 2)          # (1, 49, 2048), as inference did
        return g, g.mean(dim=1)


class _TransformerStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, words, grid):
        logits, attn = self.m.decode(words, self.m.encode_image(grid), want_attn=True)
        return logits[:, -1], attn


class _LSTMInit(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pooled):
        return self.m.init_state(pooled)


class _LSTMStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, word, h, c):
        logits, (h, c) = self.m.step(word, (h, c))
        return logits, h, c


def _to_onnx(module, args, path, names_in, names_out, dynamic_shapes=None):
    """Export, then run the file with ONNX Runtime on the same inputs and compare with torch."""
    import numpy as np
    import onnxruntime as ort
    module.eval()
    tmp = path.with_name(path.stem + ".tmp.onnx")
    torch.onnx.export(module, args, str(tmp), input_names=names_in, output_names=names_out, dynamo=True,
                      dynamic_shapes=dynamic_shapes, external_data=False, opset_version=18, verbose=False)
    with torch.inference_mode():
        want = module(*args)
    got = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"]).run(
        None, {n: a.numpy() for n, a in zip(names_in, args)})
    worst = max(float(np.abs(g - w.numpy()).max()) for g, w in zip(got, want))
    if worst > 1e-3:
        tmp.unlink()
        raise SystemExit(f"{path.name}: ONNX Runtime differs from torch by {worst:.2e}")
    tmp.replace(path)
    print(f"  {path.name:22s} {path.stat().st_size / 1e6:5.1f} MB | max diff vs torch {worst:.1e}")


def export_onnx(dst_dir):
    """Every .pt in dst_dir -> ONNX, using the float16 weights cast to float32 (what the torch app ran)."""
    torch.backends.mha.set_fastpath_enabled(False)       # the fused attention kernel has no ONNX form
    torch.manual_seed(0)
    pt = dst_dir / PT_ENCODER
    if not pt.exists():
        raise SystemExit(f"{pt} not found: run without --onnx-only first")
    trunk = nn.Sequential(*list(torchvision.models.resnet50(weights=None).children())[:-2])
    trunk.load_state_dict(full(torch.load(pt, map_location="cpu", weights_only=True)))
    _to_onnx(_Encoder(trunk), (torch.randn(1, 3, 224, 224),), dst_dir / config.ONNX_ENCODER,
             ["pixels"], ["grid", "pooled"])

    B, T = torch.export.Dim("B", min=1, max=16), torch.export.Dim("T", min=1, max=64)
    for kind in config.KINDS:
        for lang in config.LANGS:
            pt = dst_dir / pt_file(kind, lang)
            if not pt.exists():
                continue
            ck = torch.load(pt, map_location="cpu", weights_only=True)
            itos = list(ck["itos"])
            assert itos[:4] == ["<pad>", "<start>", "<end>", "<unk>"], f"{pt.name}: unexpected special tokens"
            model = build(kind, len(itos), ck["cfg"])
            model.load_state_dict(full(ck["model"]), strict=True)
            graphs = config.onnx_files(kind, lang)
            if kind == "transformer":
                words = torch.randint(4, len(itos), (3, 5))
                _to_onnx(_TransformerStep(model), (words, torch.randn(3, 49, 2048)), dst_dir / graphs[0],
                         ["words", "grid"], ["logits", "attn"], {"words": {0: B, 1: T}, "grid": {0: B}})
            else:
                hidden = ck["cfg"]["hidden_dim"]
                _to_onnx(_LSTMInit(model), (torch.randn(3, 2048),), dst_dir / graphs[0],
                         ["pooled"], ["h", "c"], {"pooled": {0: B}})
                _to_onnx(_LSTMStep(model), (torch.randint(4, len(itos), (3,)), torch.randn(1, 3, hidden),
                                            torch.randn(1, 3, hidden)), dst_dir / graphs[1],
                         ["word", "h", "c"], ["logits", "h_out", "c_out"],
                         {"word": {0: B}, "h": {1: B}, "c": {1: B}})
            meta = dst_dir / graphs[-1]
            meta.write_text(json.dumps({"kind": kind, "lang": lang, "itos": itos, "max_words": int(ck["max_words"])},
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  {meta.name:22s} vocab {len(itos)} | max_words {ck['max_words']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("../checkpoints"))
    ap.add_argument("--dst", type=Path, default=config.MODELS_DIR)
    ap.add_argument("--force-encoder", action="store_true", help="re-export the ResNet-50 encoder too")
    ap.add_argument("--onnx-only", action="store_true", help="skip step 1; convert the .pt files already in --dst")
    args = ap.parse_args()

    if not args.onnx_only:
        if not args.src.is_dir():
            raise SystemExit(f"checkpoint folder not found: {args.src}")
        args.dst.mkdir(parents=True, exist_ok=True)
        print(f"exporting from {args.src} to {args.dst}")
        export_encoder(args.dst, args.force_encoder)
        for src in sorted(args.src.glob("*_best.pt")):
            if NAME.match(src.name):
                export_decoder(src, args.dst)
        export_metrics(args.src, args.dst)
        skipped = sorted(p.name for p in args.src.glob("*_last.pt"))
        if skipped:
            print(f"  skipped {len(skipped)} *_last.pt file(s): {', '.join(skipped)}")

    print(f"\nONNX in {args.dst}")
    export_onnx(args.dst)

    print("\navailable in the app:")
    for kind in config.KINDS:
        row = "  ".join(f"{lang} {'yes' if all((args.dst / f).exists() for f in config.onnx_files(kind, lang)) else 'missing'}"
                        for lang in config.LANGS)
        print(f"  {kind:12s} {row}")
    total = sum(p.stat().st_size for p in args.dst.glob("*.onnx"))
    print(f"\nONNX total (what the server downloads): {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
