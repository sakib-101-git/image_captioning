"""Flask web app: Bilingual Image Caption Generation.

    flask --app app run --debug
"""
import io
import json
import logging
import time

from flask import Flask, Request, abort, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from captioner import config, inference

SAMPLE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
LANG_CHOICES = {"en": ("en",), "bn": ("bn",), "both": ("en", "bn")}
LANG_NAMES = {"en": "English", "bn": "Bangla"}

MESSAGES = {
    "no_image": "Choose a photo first.",
    "empty": "That file is empty. Choose a photo.",
    "not_image": "That file is not an image. Try a JPG or PNG.",
    "too_large": "That photo is too large. Try one under {mb} MB.",
    "too_many_pixels": "That photo is too large. Try a smaller one.",
    "bad_lang": "Choose English, বাংলা or Both.",
    "bad_model": "Choose Transformer or LSTM.",
    "bad_sample": "That sample is not available. Pick another one.",
    "coming_soon": "{lang} captions are coming soon. Try {other}.",
    "no_models": "The captioning models are not installed yet.",
    "server": "Something went wrong on our side. Please try again.",
    "not_found": "Not found.",
    "method": "That action is not allowed here.",
}

CSP = ("default-src 'self'; img-src 'self' blob: data:; style-src 'self' https://fonts.googleapis.com; "
       "font-src https://fonts.gstatic.com; script-src 'self'; connect-src 'self'; object-src 'none'; "
       "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")

log = logging.getLogger(__name__)


class InMemoryRequest(Request):
    """Keep uploaded files in memory. Werkzeug would otherwise spool files over 500 KB to a temp file."""
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


def error(key, status, **fmt):
    return jsonify(error=MESSAGES[key].format(**fmt)), status


def list_samples(folder):
    """[{"id", "url", "alt", "file"}] for the photos in folder; alt text from samples.json or the file name."""
    if not folder.is_dir():
        return []
    alts = {}
    if (folder / "samples.json").exists():
        try:
            alts = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("samples.json could not be read; using file names as alt text")
    items = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in SAMPLE_TYPES and p.is_file() and not p.name.startswith("."):
            alt = alts.get(p.stem) or p.stem.replace("-", " ").replace("_", " ").strip().capitalize()
            items.append({"id": p.stem, "file": p.name, "alt": alt})
    return items


MODEL_NAMES = {"transformer": "Transformer", "lstm": "LSTM", "nearest": "Nearest photo"}


def load_metrics(models_dir):
    """View model for the Results section from models/metrics.json, or None when the file is missing."""
    try:
        data = json.loads((models_dir / "metrics.json").read_text(encoding="utf-8"))
        scores = {(r["model"], r["lang"]): r for r in data.get("rows", [])}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    rows = []
    for model, lang in [("transformer", "en"), ("lstm", "en"), ("transformer", "bn"), ("lstm", "bn"), ("nearest", "en")]:
        r = scores.get((model, lang))
        if model == "nearest" and r is None:
            continue
        rows.append({"model": model, "lang": lang, "name": MODEL_NAMES[model], "scores": r})
    english = [r for r in rows if r["lang"] == "en" and r["model"] != "nearest" and r["scores"]]
    best = max(english, key=lambda r: r["scores"]["cider"], default=None)
    for r in rows:
        r["best"] = r is best
    lede = None
    if best:
        cider = best["scores"]["cider"]
        lede = {"model": best["name"], "cider": f"{cider:.3f}", "versus": None}
        base = scores.get(("nearest", "en"))
        if base and base.get("cider"):
            ratio = cider / base["cider"]
            lede["versus"] = ("about twice" if 1.75 <= ratio < 2.25 else
                              "about three times" if 2.75 <= ratio < 3.25 else f"{ratio:.1f} times")
    return {"rows": rows, "lede": lede, "test_photos": data.get("test_photos"), "decoding": data.get("decoding", "beam 3")}


def availability():
    """{"transformer": {"en": True, "bn": False}, ...} from the files on disk (nothing is loaded)."""
    av = inference.available()
    return {k: {l: av[(k, l)] for l in config.LANGS} for k in config.KINDS}


def create_app(test_config=None):
    app = Flask(__name__)
    app.request_class = InMemoryRequest
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH,
        SAMPLES_DIR=config.SAMPLES_DIR,
        SEND_FILE_MAX_AGE_DEFAULT=3600,
    )
    if test_config:
        app.config.update(test_config)
    app.json.ensure_ascii = False             # Bangla stays readable UTF-8 in responses

    def samples():
        return [dict(s, url=url_for("sample_file", filename=s["file"])) for s in list_samples(app.config["SAMPLES_DIR"])]

    # ------------------------------------------------------------------ pages

    @app.get("/")
    def index():
        return render_template("index.html", availability=availability(), samples=samples(),
                               metrics=load_metrics(config.MODELS_DIR), beam=config.BEAM_SIZE)

    @app.get("/healthz")
    def healthz():
        return jsonify(ok=True)

    @app.get("/samples/<path:filename>")
    def sample_file(filename):
        if filename not in {s["file"] for s in list_samples(app.config["SAMPLES_DIR"])}:
            abort(404)
        return send_from_directory(app.config["SAMPLES_DIR"], filename)

    # ------------------------------------------------------------------ API

    @app.get("/api/samples")
    def api_samples():
        return jsonify([{k: s[k] for k in ("id", "url", "alt")} for s in samples()])

    @app.post("/api/caption")
    def api_caption():
        t0 = time.perf_counter()
        lang = (request.form.get("lang") or "both").lower()
        kind = (request.form.get("model") or "transformer").lower()
        want_attn = (request.form.get("attention") or "0").lower() in ("1", "true", "on", "yes")
        if lang not in LANG_CHOICES:
            return error("bad_lang", 400)
        if kind not in config.KINDS:
            return error("bad_model", 400)

        # the photo: an upload, or one of our samples
        upload = request.files.get("image")
        sample_id = request.form.get("sample")
        if upload is not None and upload.filename != "":
            data = upload.read()
            if not data:
                return error("empty", 400)
        elif sample_id:
            match = next((s for s in list_samples(app.config["SAMPLES_DIR"]) if s["id"] == sample_id), None)
            if match is None:
                return error("bad_sample", 400)
            data = (app.config["SAMPLES_DIR"] / match["file"]).read_bytes()
        else:
            return error("no_image", 400)

        try:
            image = inference.open_image(data)
        except inference.ImageError as e:
            return error("too_many_pixels", 413) if e.reason == "too_large" else error("not_image", 415)
        finally:
            del data

        # which models exist right now
        av = inference.available()
        if not any(av.values()):
            return error("no_models", 503)
        langs = LANG_CHOICES[lang]
        for l in langs:
            if not av[(kind, l)]:
                other = next((o for o in config.LANGS if av[(kind, o)]), None)
                return error("coming_soon", 400, lang=LANG_NAMES[l],
                             other=LANG_NAMES[other] if other else "the other model")

        try:
            result = inference.caption(image, langs=langs, kind=kind, attention=want_attn)
        except inference.ModelUnavailable:
            return error("no_models", 503)
        except Exception:
            log.exception("caption failed (model=%s, lang=%s)", kind, lang)   # never logs the image
            return error("server", 500)

        body = {"captions": result["captions"], "model": kind,
                "ms": round((time.perf_counter() - t0) * 1000)}
        if "attention" in result:
            body["attention"] = result["attention"]
        return jsonify(body)

    # ------------------------------------------------------------------ errors and headers

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error("too_large", 413, mb=app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024))

    @app.errorhandler(HTTPException)
    def http_error(e):
        if request.path.startswith("/api/"):
            key = {404: "not_found", 405: "method", 413: "too_large"}.get(e.code)
            msg = MESSAGES[key].format(mb=app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)) if key else e.description
            return jsonify(error=msg), e.code
        return e

    @app.errorhandler(Exception)
    def unhandled(e):
        log.exception("unhandled error on %s", request.path)
        return error("server", 500)

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if request.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        if resp.mimetype == "text/html":
            resp.headers.setdefault("Content-Security-Policy", CSP)
        return resp

    return app
