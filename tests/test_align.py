import numpy as np
import pytest

from apollon.faces.align import ARCFACE_112, align_face, center_crop, similarity_transform, template


def test_similarity_recovers_known_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 200, (5, 2)).astype(np.float32)
    ang, s, t = 0.3, 1.7, np.array([12.0, -5.0])
    r = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * s
    dst = src @ r.T + t
    m = similarity_transform(src, dst)
    np.testing.assert_allclose(m[:, :2], r, atol=1e-4)
    np.testing.assert_allclose(m[:, 2], t, atol=1e-3)


def test_template_is_centered_and_scaled():
    t = template(256, 150)
    assert t.shape == (5, 2)
    np.testing.assert_allclose(t, ARCFACE_112 / 112 * 150 + 53, atol=1e-5)


def test_align_maps_landmarks_onto_template():
    img = np.zeros((400, 400, 3), np.uint8)
    lm = template(256, 150) * 1.3 + 40  # face somewhere in a larger image
    m = similarity_transform(lm, template(256, 150))
    mapped = lm @ m[:, :2].T + m[:, 2]
    np.testing.assert_allclose(mapped, template(256, 150), atol=1e-3)
    out = align_face(img, lm)
    assert out.shape == (256, 256, 3)
    assert center_crop(out).shape == (224, 224, 3)


def test_landmark_order_from_detector_on_real_face():
    """YuNet's first landmark must be the image-left eye (matches the ArcFace template order)."""
    pytest.importorskip("cv2")
    from apollon.data.fairface import RAW_DIR

    files = sorted((RAW_DIR / "1.25").glob("validation-*.parquet"))
    if not files:
        pytest.skip("FairFace not downloaded")
    import cv2
    import pyarrow.parquet as pq

    from apollon.faces.detect import FaceDetector

    rows = pq.read_table(files[0]).slice(0, 20).to_pylist()
    det = FaceDetector()
    n = 0
    for r in rows:
        im = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        f = det.detect_main(im)
        if f is None:
            continue
        n += 1
        assert f.landmarks[0, 0] < f.landmarks[1, 0]  # left eye left of right eye
        assert f.landmarks[2, 1] < f.landmarks[3, 1]  # nose above mouth
    assert n >= 15


def test_openai_clip_uses_quickgelu():
    """Regression: OpenAI CLIP weights need QuickGELU (open_clip defaults to GELU for 'ViT-B-16')."""
    pytest.importorskip("open_clip")
    from apollon.models.backbone import load_backbone

    m = load_backbone("clip_b16")
    acts = {type(mod).__name__ for mod in m.modules()}
    assert "QuickGELU" in acts
