"""apollon.runtime (torch-free serving path) and the web server, on a tiny exported stand-in model."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from apollon.runtime import RuntimePredictor, make_views, softmax_t

SIZES = {"race": 7, "gender": 2, "age": 9, "continent": 3, "subregion": 4, "country": 5, "geocell": 6}


def test_runtime_does_not_import_torch():
    code = "import sys, apollon.runtime; assert 'torch' not in sys.modules, 'torch imported'"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_views_match_training_preprocessing():
    from apollon.faces.mask import face_ellipse
    from apollon.train.augment import to_input

    x = np.random.default_rng(0).integers(0, 256, (3, 256, 256, 3), dtype=np.uint8)
    mask = face_ellipse("loose")
    v = make_views(x, mask)
    t = torch.from_numpy(x)
    ref_full = to_input(t, torch.from_numpy(mask), faceonly=False).numpy()
    ref_fo = to_input(t, torch.from_numpy(mask), faceonly=True).numpy()
    np.testing.assert_allclose(v[:3], ref_full, atol=1e-7)
    np.testing.assert_allclose(v[3:], ref_fo, atol=1e-7)


def test_age_point():
    from apollon.runtime import age_edges, age_point

    e = age_edges(["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"])
    assert e.tolist() == [0, 3, 10, 20, 30, 40, 50, 60, 70, 85]
    p = np.zeros((3, 9))
    p[0, 4] = 1  # all mass in 30-39 -> its middle
    p[1, 3], p[1, 4] = 0.5, 0.5  # split between 20-29 and 30-39 -> the shared edge
    p[2, 4], p[2, 5] = 0.4, 0.6  # leaning to 40-49 -> inside 40-49, near its lower end
    np.testing.assert_allclose(age_point(p, e), [35, 30, 40 + 10 / 6], atol=1e-6)


def test_softmax_t_matches_temperature_on_probs():
    from apollon.calib.temperature import apply_temperature

    z = np.random.default_rng(1).normal(0, 3, (20, 9))
    p = softmax_t(z)
    np.testing.assert_allclose(softmax_t(z, 1.7), apply_temperature(p, 1.7), atol=1e-6)


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 8, 8), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        self.heads = torch.nn.ModuleList(torch.nn.Linear(8, n) for n in SIZES.values())

    def forward(self, x):
        f = self.f(x)
        return tuple(h(f) for h in self.heads)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    from apollon.faces.detect import YUNET_PATH

    if not YUNET_PATH.exists():
        pytest.skip("YuNet model not downloaded")
    d = tmp_path_factory.mktemp("bundle")
    torch.manual_seed(0)
    heads = list(SIZES)
    torch.onnx.export(_Tiny().eval(), (torch.rand(2, 3, 224, 224),), str(d / "model.fp32.onnx"), input_names=["x01"],
                      output_names=heads, dynamic_axes={"x01": {0: "n"}} | {h: {0: "n"} for h in heads},
                      opset_version=17, dynamo=False)  # fmt: skip
    shutil.copy(YUNET_PATH, d / "yunet.onnx")
    lac = {"method": "lac", "alpha": 0.1, "qhat": 0.8}
    keys = ["race", "gender", "age"] + [f"{v}/{h}" for v in ("full", "faceonly") for h in heads[3:]]
    meta = {
        "format": 1, "kind": "teacher", "name": "tiny", "backbone": "tiny", "backbone_license": "-",
        "wiki_dataset": "test", "exported": "2026-01-01", "default_geo_mode": "faceonly",
        "models": {"fp32": "model.fp32.onnx"},
        "detector": {"file": "yunet.onnx", "score_threshold": 0.6, "nms_threshold": 0.3, "max_side": 1024,
                     "min_side": 320},
        "input": {"preset": "loose", "aligned_size": 256, "crop": 224, "gray": 128},
        "heads": heads, "ff_heads": ["race", "gender", "age"],
        "classes": {h: [f"{h}{i}" for i in range(n)] for h, n in SIZES.items()}
        | {"age": ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]},
        "class_names": {"country": {f"country{i}": f"Country {i}" for i in range(5)}},
        "geocells": {"lat": np.linspace(-60, 60, 6).tolist(), "lon": np.linspace(-150, 150, 6).tolist()},
        "calibration": {"alpha": 0.1, "method": "lac_classwise",
                        "heads": {k: {"temperature": 1.5, "conformal": lac} for k in keys}},
    }  # fmt: skip
    (d / "bundle.json").write_text(json.dumps(meta))
    return d


def test_runtime_outputs(bundle):
    rt = RuntimePredictor(bundle, "fp32", threads=1)
    x = np.random.default_rng(0).integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
    p = rt.predict_aligned(x)
    assert set(p) == {"race", "gender", "age"} | {f"{v}/{h}" for v in ("full", "faceonly") for h in list(SIZES)[3:]}
    for k, v in p.items():
        assert v.shape == (2, SIZES[k.split("/")[-1]])
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-5)
    assert not np.allclose(p["full/country"], p["faceonly/country"])  # the two views differ
    s = rt.sets(p)
    assert all(v.any(1).all() for v in s.values())  # never empty


def _face_jpeg() -> bytes | None:
    from apollon.data.fairface import RAW_DIR

    files = sorted((RAW_DIR / "1.25").glob("validation-*.parquet"))
    if not files:
        return None
    import pyarrow.parquet as pq

    return pq.read_table(files[0]).slice(0, 1).to_pylist()[0]["image"]["bytes"]


def test_server_predict(bundle):
    from fastapi.testclient import TestClient
    from PIL import Image

    sys.path.insert(0, str(__import__("apollon").paths.REPO_ROOT))
    from server.app import create_app

    rt = RuntimePredictor(bundle, "fp32", threads=1)
    with TestClient(create_app(rt)) as c:
        m = c.get("/api/meta").json()
        assert m["model"]["name"] == "tiny" and len(m["geocells"]["lat"]) == 6

        blank = io.BytesIO()
        Image.new("RGB", (64, 48), "white").save(blank, "PNG")
        r = c.post("/api/predict", files={"image": ("x.png", blank.getvalue(), "image/png")}).json()
        assert r["faces"] == [] and r["image"] == {"w": 64, "h": 48}

        assert c.post("/api/predict", files={"image": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 415

        jpg = _face_jpeg()
        if jpg is None:
            pytest.skip("FairFace not downloaded")
        r = c.post("/api/predict", files={"image": ("f.jpg", jpg, "image/jpeg")}).json()
        assert len(r["faces"]) >= 1
        f = r["faces"][0]
        assert len(f["race"]["p"]) == 7 and f["race"]["set"]
        assert len(f["geo"]["faceonly"]["geocell"]["p"]) == 6
        assert f["avatar"].startswith("data:image/jpeg;base64,")
        assert 0 <= f["age_years"] <= 85


def test_server_applies_exif_orientation():
    from PIL import Image

    sys.path.insert(0, str(__import__("apollon").paths.REPO_ROOT))
    from server.app import decode

    im = Image.new("RGB", (40, 20), "white")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW when displayed
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif.tobytes())
    assert decode(buf.getvalue()).shape == (40, 20, 3)


def test_fetch_bundle_from_hub(bundle, tmp_path, monkeypatch):
    """APOLLON_HF_REPO: the server downloads bundle.json, the model for its precision and the detector, nothing else."""
    import huggingface_hub

    sys.path.insert(0, str(__import__("apollon").paths.REPO_ROOT))
    from server import app as server_app

    (bundle / "model.int8.onnx").write_bytes(b"")  # in the repo but not asked for
    fetched = []

    def fake_download(repo_id, filename, *, revision=None, local_dir=None, **_):
        assert (repo_id, revision) == ("me/teacher", "v1")
        fetched.append(filename)
        shutil.copy(bundle / filename, local_dir / filename)
        return str(local_dir / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    dest = tmp_path / "dl"
    dest.mkdir()
    monkeypatch.setenv("APOLLON_HF_REPO", "me/teacher")
    monkeypatch.setenv("APOLLON_HF_REVISION", "v1")
    monkeypatch.setenv("APOLLON_BUNDLE", str(dest))
    assert server_app.resolve_bundle("fp32") == dest
    assert fetched == ["bundle.json", "model.fp32.onnx", "yunet.onnx"]
    assert RuntimePredictor(dest, "fp32", threads=1).name == "tiny"
    with pytest.raises(ValueError, match="no 'int8' model"):
        server_app.fetch_bundle("me/teacher", dest, "int8", "v1")
