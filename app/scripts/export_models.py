"""Export trained checkpoints to small float16 files that the web app loads.

    python scripts/export_models.py --src ../checkpoints --dst models

Reads   <src>/{kind}_{lang}_best.pt     (*_last.pt files are ignored)
Writes  <dst>/{kind}_{lang}.pt          {"kind", "lang", "cfg", "itos", "max_words", "model"}  float16
        <dst>/encoder_resnet50.pt       ResNet-50 IMAGENET1K_V1 without avgpool/fc, float16

Every model is rebuilt and loaded with strict=True before it is written, so a checkpoint that
does not match the architecture fails here and not in the app. Re-run after (re)training.
"""
import argparse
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

    out = dst_dir / config.model_file(kind, lang)
    save_atomic({"kind": kind, "lang": lang, "cfg": cfg, "itos": list(ck["itos"]),
                 "max_words": int(ck["max_words"]), "model": half(model.state_dict())}, out)
    epoch = ck.get("epoch", "?")
    val = f"{ck['val_loss']:.4f}" if "val_loss" in ck else "?"
    print(f"  {out.name:20s} epoch {epoch!s:>3} | val_loss {val} | vocab {len(ck['itos']):5d} | "
          f"max_words {ck['max_words']:2d} | {out.stat().st_size / 1e6:5.1f} MB   <- {src.name}")
    return kind, lang


def export_encoder(dst_dir, force):
    out = dst_dir / config.ENCODER_FILE
    if out.exists() and not force:
        print(f"  {out.name:20s} already there ({out.stat().st_size / 1e6:.1f} MB), use --force-encoder to redo")
        return
    resnet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    encoder = nn.Sequential(*list(resnet.children())[:-2])  # drop avgpool + fc, exactly as notebook 01
    save_atomic(half(encoder.state_dict()), out)
    print(f"  {out.name:20s} ResNet-50 IMAGENET1K_V1 | {out.stat().st_size / 1e6:5.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("../checkpoints"))
    ap.add_argument("--dst", type=Path, default=config.MODELS_DIR)
    ap.add_argument("--force-encoder", action="store_true", help="re-export the ResNet-50 encoder too")
    args = ap.parse_args()

    if not args.src.is_dir():
        raise SystemExit(f"checkpoint folder not found: {args.src}")
    args.dst.mkdir(parents=True, exist_ok=True)

    print(f"exporting from {args.src} to {args.dst}")
    export_encoder(args.dst, args.force_encoder)
    found = set()
    for src in sorted(args.src.glob("*_best.pt")):
        if NAME.match(src.name):
            found.add(export_decoder(src, args.dst))
    skipped = sorted(p.name for p in args.src.glob("*_last.pt"))
    if skipped:
        print(f"  skipped {len(skipped)} *_last.pt file(s): {', '.join(skipped)}")

    print("\navailable in the app:")
    for kind in config.KINDS:
        row = "  ".join(f"{lang} {'yes' if (kind, lang) in found or (args.dst / config.model_file(kind, lang)).exists() else 'missing'}"
                        for lang in config.LANGS)
        print(f"  {kind:12s} {row}")
    total = sum(p.stat().st_size for p in args.dst.glob("*.pt"))
    print(f"\n{args.dst} total: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
