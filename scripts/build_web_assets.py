"""Static assets for the web app (server/static/), so the page makes no third-party requests.

  server/static/data/world.json      simplified Natural Earth admin-0 countries (public domain), keyed by the same
                                     ISO3 codes as the model's country labels (apollon.geo.countries)
  server/static/vendor/d3.min.js     d3 v7 (ISC)
  server/static/vendor/inter.woff2   Inter variable font, latin subset (SIL OFL 1.1)

uv run python scripts/build_web_assets.py [--tolerance 0.06]
"""

from __future__ import annotations

import argparse
import json
import urllib.request

from shapely.geometry import MultiPolygon, mapping
from shapely.geometry.polygon import orient

from apollon import paths
from apollon.geo.countries import countries

STATIC = paths.REPO_ROOT / "server" / "static"
VENDOR = {
    "d3.min.js": "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js",
    "inter.woff2": "https://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5.1.0/files/inter-latin-wght-normal.woff2",
}


def rounded(geom, nd: int = 2) -> dict:
    def r(c):
        return [r(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], nd), round(c[1], nd)]

    g = mapping(geom)
    return {"type": g["type"], "coordinates": r(g["coordinates"])}


def world(tolerance: float, min_area: float) -> dict:
    feats = []
    for row in countries().itertuples():
        if row.iso3 == "ATA":  # Antarctica: nobody in the data, wastes a third of the map
            continue
        parts = list(row.geometry.geoms) if isinstance(row.geometry, MultiPolygon) else [row.geometry]
        big = max(parts, key=lambda p: p.area)
        keep = [p for p in parts if p.area >= min_area or p is big]  # drop specks, keep at least the main island
        g = MultiPolygon(keep).simplify(tolerance, preserve_topology=True)
        if g.is_empty:
            continue
        # d3-geo reads polygons on the sphere: the exterior ring must be clockwise, or the polygon is read as
        # "everything except the country" (GeoJSON/shapely use the opposite, counter-clockwise convention)
        polys = list(g.geoms) if hasattr(g, "geoms") else [g]
        g = MultiPolygon([orient(q, sign=-1.0) for q in polys])
        feats.append({"type": "Feature", "id": row.iso3, "properties": {"name": row.name}, "geometry": rounded(g)})
    return {"type": "FeatureCollection", "features": feats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerance", type=float, default=0.06, help="simplification in degrees")
    ap.add_argument("--min-area", type=float, default=0.02, help="drop islands smaller than this (sq. degrees)")
    args = ap.parse_args()
    (STATIC / "data").mkdir(parents=True, exist_ok=True)
    (STATIC / "vendor").mkdir(parents=True, exist_ok=True)
    w = world(args.tolerance, args.min_area)
    f = STATIC / "data" / "world.json"
    f.write_text(json.dumps(w, separators=(",", ":")))
    print(f"{f}: {len(w['features'])} countries, {f.stat().st_size / 1e3:.0f} KB")
    for name, url in VENDOR.items():
        req = urllib.request.Request(url, headers={"User-Agent": "apollon-build/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            (STATIC / "vendor" / name).write_bytes(r.read())
        print(f"vendor/{name}: {(STATIC / 'vendor' / name).stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
