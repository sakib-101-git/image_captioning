import functools
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from app import create_app                       # noqa: E402
from captioner import config, inference          # noqa: E402

SKIP_REASON = ("exported weights not found in app/models/ "
               "(run: python scripts/export_models.py --src ../checkpoints --dst models)")


@pytest.fixture
def app(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    return create_app({"TESTING": True, "SAMPLES_DIR": samples})


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def require_model():
    """Call require_model(kind, lang) to skip a test when that model has not been exported."""
    def check(kind, *langs):
        av = inference.available()
        missing = [l for l in langs if not av[(kind, l)]]
        if missing:
            pytest.skip(f"{kind}/{','.join(missing)}: {SKIP_REASON}")
    return check


def image_bytes(fmt="JPEG", size=(320, 240), color=(180, 120, 60), mode="RGB", **save):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, fmt, **save)
    return buf.getvalue()


@functools.lru_cache
def photo():
    """A small but non-trivial picture (gradient + shapes) so the models have something to describe."""
    im = Image.new("RGB", (400, 300))
    px = im.load()
    for x in range(400):
        for y in range(300):
            px[x, y] = (x * 255 // 400, y * 255 // 300, 140)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()
