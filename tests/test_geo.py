import numpy as np

from apollon.geo.geocells import GeoCells, haversine_km
from apollon.geo.targets import mixture_targets, smooth_targets


def test_haversine_known_distance():
    # Vienna -> Berlin ~ 524 km
    assert abs(haversine_km(48.2082, 16.3738, 52.52, 13.405) - 524) < 5


def _toy_cells():
    rng = np.random.default_rng(0)
    centers = [(48.2, 16.4), (40.7, -74.0), (35.7, 139.7), (-23.5, -46.6)]
    lat = np.concatenate([c[0] + rng.normal(0, 1, 500) for c in centers])
    lon = np.concatenate([c[1] + rng.normal(0, 1, 500) for c in centers])
    return GeoCells.fit(lat, lon, k=8, iters=10, min_count=5)


def test_geocells_cover_clusters_and_assign():
    cells = _toy_cells()
    assert 4 <= len(cells) <= 8
    a = cells.assign(np.array([48.2, 35.7]), np.array([16.4, 139.7]))
    d = haversine_km(cells.lat[a], cells.lon[a], np.array([48.2, 35.7]), np.array([16.4, 139.7]))
    assert (d < 300).all()


def test_smooth_targets_peak_at_true_cell():
    cells = _toy_cells()
    idx, p = smooth_targets(cells, np.array([48.2]), np.array([16.4]), topk=4)
    assert abs(p.sum() - 1) < 1e-5
    assert idx[0, p[0].argmax()] == cells.assign(np.array([48.2]), np.array([16.4]))[0]


def test_mixture_is_bimodal_and_handles_missing():
    cells = _toy_cells()
    vie, tok = cells.assign(np.array([48.2, 35.7]), np.array([16.4, 139.7]))
    t = mixture_targets(
        cells,
        {
            "self": (np.array([48.2, 48.2]), np.array([16.4, 16.4])),
            "father": (np.array([35.7, np.nan]), np.array([139.7, np.nan])),
        },
        weights={"self": 0.5, "father": 0.5},
    )
    np.testing.assert_allclose(t.sum(1), 1, atol=1e-5)
    near_vie = haversine_km(cells.lat, cells.lon, 48.2, 16.4) < 600
    near_tok = haversine_km(cells.lat, cells.lon, 35.7, 139.7) < 600
    assert vie in np.where(near_vie)[0] and tok in np.where(near_tok)[0]
    assert abs(t[0, near_vie].sum() - 0.5) < 0.05 and abs(t[0, near_tok].sum() - 0.5) < 0.05  # two modes
    assert t[1, near_vie].sum() > 0.95 and t[1, near_tok].sum() < 1e-3  # father missing -> all on self
