import io
import sys
from pathlib import Path

import pytest
from PIL import Image

from conftest import image_bytes, photo
from captioner import config, inference


def post(client, data=None, image=None, filename="photo.jpg", **form):
    payload = dict(form)
    if image is not None:
        payload["image"] = (io.BytesIO(image), filename)
    return client.post("/api/caption", data=payload, content_type="multipart/form-data")


# --------------------------------------------------------------------------- pages and health

def test_healthz_does_not_load_models(client, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("healthz must not load models")
    monkeypatch.setattr(inference, "_get_encoder", boom)
    monkeypatch.setattr(inference, "_get_decoder", boom)
    r = client.get("/healthz")
    assert r.status_code == 200 and r.get_json() == {"ok": True}


def test_index_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Bilingual Image Caption Generation" in r.get_data(as_text=True)


# --------------------------------------------------------------------------- samples

def test_samples_empty(client):
    r = client.get("/api/samples")
    assert r.status_code == 200 and r.get_json() == []


def test_samples_listed_and_served(app, client):
    folder = app.config["SAMPLES_DIR"]
    (folder / "dog-on-beach.jpg").write_bytes(image_bytes())
    (folder / "notes.txt").write_text("not a sample")
    items = client.get("/api/samples").get_json()
    assert items == [{"id": "dog-on-beach", "url": "/samples/dog-on-beach.jpg", "alt": "Dog on beach"}]
    assert client.get(items[0]["url"]).status_code == 200
    assert client.get("/samples/notes.txt").status_code == 404
    assert client.get("/samples/../conftest.py").status_code == 404


def test_samples_alt_override(app, client):
    folder = app.config["SAMPLES_DIR"]
    (folder / "img1.png").write_bytes(image_bytes("PNG"))
    (folder / "samples.json").write_text('{"img1": "Two children on a slide"}', encoding="utf-8")
    assert client.get("/api/samples").get_json()[0]["alt"] == "Two children on a slide"


# --------------------------------------------------------------------------- validation (no weights needed)

def test_no_image(client):
    r = post(client)
    assert r.status_code == 400 and r.get_json()["error"] == "Choose a photo first."


def test_empty_file(client):
    r = post(client, image=b"")
    assert r.status_code == 400 and "empty" in r.get_json()["error"]


def test_not_an_image(client):
    r = post(client, image=b"%PDF-1.4 this is not a picture", filename="holiday.jpg")
    assert r.status_code == 415
    assert r.get_json()["error"] == "That file is not an image. Try a JPG or PNG."


def test_truncated_image(client):
    r = post(client, image=image_bytes()[:200])
    assert r.status_code == 415


def test_too_large_upload(client):
    r = post(client, image=b"\0" * (config.MAX_CONTENT_LENGTH + 1))
    assert r.status_code == 413
    assert r.get_json()["error"] == "That photo is too large. Try one under 10 MB."


def test_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_PIXELS", 10_000)
    r = post(client, image=image_bytes(size=(200, 200)))
    assert r.status_code == 413 and "too large" in r.get_json()["error"]


@pytest.mark.parametrize("field,value,message", [
    ("lang", "fr", "Choose English, বাংলা or Both."),
    ("model", "gpt", "Choose Transformer or LSTM."),
])
def test_bad_choices(client, field, value, message):
    r = post(client, image=image_bytes(), **{field: value})
    assert r.status_code == 400 and r.get_json()["error"] == message


def test_unknown_sample(client):
    r = post(client, sample="does-not-exist")
    assert r.status_code == 400 and "sample" in r.get_json()["error"]


def test_missing_language_is_coming_soon(client, monkeypatch):
    av = {(k, l): l == "en" for k in config.KINDS for l in config.LANGS}
    monkeypatch.setattr(inference, "available", lambda: av)
    r = post(client, image=image_bytes(), lang="both")
    assert r.status_code == 400
    assert r.get_json()["error"] == "Bangla captions are coming soon. Try English."


def test_no_models_installed(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "empty")
    r = post(client, image=image_bytes())
    assert r.status_code == 503 and r.get_json()["error"] == "The captioning models are not installed yet."


def test_server_error_is_friendly(client, monkeypatch):
    monkeypatch.setattr(inference, "available", lambda: {(k, l): True for k in config.KINDS for l in config.LANGS})
    def fail(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(inference, "caption", fail)
    r = post(client, image=image_bytes())
    assert r.status_code == 500
    assert r.get_json()["error"] == "Something went wrong on our side. Please try again."


def test_api_404_is_json(client):
    r = client.get("/api/nothing-here")
    assert r.status_code == 404 and "error" in r.get_json()


def test_uploads_stay_in_memory(app):
    stream = app.request_class._get_file_stream(None, 1_000_000, "image/jpeg", "big.jpg")
    assert isinstance(stream, io.BytesIO)


# --------------------------------------------------------------------------- image decoding (no weights needed)

@pytest.mark.parametrize("fmt,mode,extra", [
    ("PNG", "RGBA", {}), ("GIF", "P", {}), ("WEBP", "RGB", {}), ("BMP", "RGB", {}), ("PNG", "L", {}),
])
def test_open_image_formats(fmt, mode, extra):
    color = 120 if mode in ("L", "P") else (10, 20, 30, 128)[: len(mode)]
    im = inference.open_image(image_bytes(fmt, mode=mode, color=color, **extra))
    assert im.mode == "RGB" and im.size == (320, 240)


def test_open_image_applies_exif_rotation():
    exif = Image.Exif()
    exif[0x0112] = 6                                       # "rotate 90 degrees", typical phone portrait
    im = inference.open_image(image_bytes(size=(400, 200), exif=exif.tobytes()))
    assert im.size == (200, 400)


def test_open_image_rejects_text():
    with pytest.raises(inference.ImageError):
        inference.open_image(b"hello")


# --------------------------------------------------------------------------- captioning (needs exported weights)

@pytest.mark.parametrize("kind", ["transformer", "lstm"])
@pytest.mark.parametrize("lang", ["en", "bn", "both"])
def test_caption_each_lang_and_model(client, require_model, kind, lang):
    langs = ["en", "bn"] if lang == "both" else [lang]
    require_model(kind, *langs)
    r = post(client, image=photo(), lang=lang, model=kind)
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert set(body["captions"]) == set(langs)
    assert all(isinstance(c, str) and c.strip() for c in body["captions"].values())
    for c in body["captions"].values():
        assert not {"<pad>", "<start>", "<unk>", "<end>"} & set(c.split())
    assert body["model"] == kind and isinstance(body["ms"], int)
    assert "attention" not in body


def test_bangla_is_bangla_script(client, require_model):
    require_model("transformer", "bn")
    caption = post(client, image=photo(), lang="bn").get_json()["captions"]["bn"]
    assert any("ঀ" <= ch <= "৿" for ch in caption)


def test_defaults_are_both_and_transformer(client, require_model):
    require_model("transformer", "en", "bn")
    body = post(client, image=photo()).get_json()
    assert body["model"] == "transformer" and set(body["captions"]) == {"en", "bn"}


def test_attention_shape(client, require_model):
    require_model("transformer", "en", "bn")
    body = post(client, image=photo(), lang="both", model="transformer", attention="1").get_json()
    assert set(body["attention"]) == {"en", "bn"}
    for lang, att in body["attention"].items():
        assert att["words"] == body["captions"][lang].split()
        assert len(att["maps"]) == len(att["words"]) > 0
        for m in att["maps"]:
            assert len(m) == 49
            assert all(0.0 <= v <= 1.0 for v in m) and max(m) == pytest.approx(1.0)


def test_no_attention_for_lstm(client, require_model):
    require_model("lstm", "en")
    body = post(client, image=photo(), lang="en", model="lstm", attention="1").get_json()
    assert "attention" not in body


def test_caption_from_sample(app, client, require_model):
    require_model("transformer", "en")
    (app.config["SAMPLES_DIR"] / "street.jpg").write_bytes(photo())
    r = post(client, sample="street", lang="en")
    assert r.status_code == 200 and r.get_json()["captions"]["en"]


def test_large_photo_and_png(client, require_model):
    require_model("lstm", "en")
    big = image_bytes("PNG", size=(4000, 3000))
    r = post(client, image=big, filename="scan.png", lang="en", model="lstm")
    assert r.status_code == 200


def test_index_has_csp_and_availability(client, monkeypatch):
    av = {(k, l): l == "en" for k in config.KINDS for l in config.LANGS}
    monkeypatch.setattr(inference, "available", lambda: av)
    r = client.get("/")
    assert "script-src 'self'" in r.headers["Content-Security-Policy"]
    html = r.get_data(as_text=True)
    assert '"transformer": {"bn": false, "en": true}' in html or '"transformer": {"en": true, "bn": false}' in html
    assert 'class="samples"' not in html                       # samples row hidden while the folder is empty


# --------------------------------------------------------------------------- results section and metrics.json

METRICS = {"test_photos": 1000, "decoding": "beam 3", "rows": [
    {"model": "transformer", "lang": "en", "bleu4": 0.193, "rougeL": 0.453, "cider": 0.493},
    {"model": "lstm", "lang": "en", "bleu4": 0.196, "rougeL": 0.449, "cider": 0.472},
    {"model": "nearest", "lang": "en", "bleu4": 0.084, "rougeL": 0.344, "cider": 0.246},
]}


def test_page_with_metrics(client, monkeypatch, tmp_path):
    import json
    (tmp_path / "metrics.json").write_text(json.dumps(METRICS))
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    html = client.get("/").get_data(as_text=True)
    assert 'id="results"' in html and 'href="#results"' in html
    assert "The Transformer scored <b>0.493 CIDEr</b> in English, about twice a baseline" in html
    assert "1,000 unseen test photos" in html
    assert html.count('class="pending"') == 2                  # both Bangla rows: "training"
    assert '<tr class="best">' in html and "0.246" in html


def test_page_without_metrics(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)          # no metrics.json here
    r = client.get("/")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert 'id="results"' not in html and 'href="#results"' not in html
    assert 'id="how"' in html and "Good to know" in html


def test_page_with_broken_metrics(client, monkeypatch, tmp_path):
    (tmp_path / "metrics.json").write_text("{not json")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and 'id="results"' not in r.get_data(as_text=True)


def test_export_metrics_reads_results_csvs(tmp_path):
    import json
    import sys
    pytest.importorskip("torch", reason="the export script needs torch (requirements-dev.txt)")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import export_models
    src, dst = tmp_path / "ck", tmp_path / "models"
    src.mkdir(); dst.mkdir()
    (src / "results_transformer_en.csv").write_text(
        ",BLEU-1,BLEU-2,BLEU-3,BLEU-4,METEOR,ROUGE-L,CIDEr\n"
        "Transformer greedy,0.594,0.409,0.271,0.176,0.194,0.45,0.467\n"
        "Transformer beam 3,0.615,0.428,0.289,0.193,0.196,0.453,0.493\n")
    (src / "results_bn.csv").write_text(
        ",BLEU-1,BLEU-2,BLEU-3,BLEU-4,ROUGE-L,CIDEr\n"
        "Nearest neighbour,0.297,0.141,0.067,0.034,0.235,0.141\n"
        "LSTM beam 3,0.477,0.287,0.161,0.09,0.349,0.295\n")
    (src / "results_en_vs_bn.csv").write_text("model,language,BLEU-1,BLEU-4,ROUGE-L,CIDEr\nLSTM beam 3,English,1,1,1,1\n")
    export_models.export_metrics(src, dst)
    data = json.loads((dst / "metrics.json").read_text())
    got = {(r["model"], r["lang"]): (r["bleu4"], r["rougeL"], r["cider"]) for r in data["rows"]}
    assert got == {("transformer", "en"): (0.193, 0.453, 0.493), ("lstm", "bn"): (0.09, 0.349, 0.295),
                   ("nearest", "bn"): (0.034, 0.235, 0.141)}


# --------------------------------------------------------------------------- ONNX server: no torch, bounded memory

def test_server_does_not_import_torch():
    import subprocess
    code = ("import sys; from app import create_app; create_app(); "
            "assert not {'torch', 'torchvision'} & set(sys.modules), 'torch was imported'")
    r = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_at_most_two_decoders_in_memory(client, require_model, monkeypatch):
    for kind in config.KINDS:
        require_model(kind, "en", "bn")
    monkeypatch.setattr(inference, "_decoders", type(inference._decoders)())
    order = [("transformer", "en"), ("lstm", "bn"), ("transformer", "bn"), ("lstm", "en"), ("lstm", "bn")]
    for kind, lang in order:
        r = post(client, image=photo(), lang=lang, model=kind)
        assert r.status_code == 200, r.get_json()
        assert len(inference.loaded()) <= config.MAX_DECODERS
        assert inference.loaded()[-1] == (kind, lang)
    assert inference.loaded() == [("lstm", "en"), ("lstm", "bn")]
