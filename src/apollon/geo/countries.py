"""Modern-country lookup and region hierarchy from Natural Earth admin-0 (public domain).

Hierarchy used by the model: continent -> UN sub-region -> country (ISO3, modern borders).
Historical states (USSR, Yugoslavia, Prussia, ...) never appear as labels: we label by where the
coordinates lie today. Citizenship (which can be historical) is kept separately.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from apollon import paths

NE_ZIP = paths.RAW / "naturalearth" / "ne_10m_admin_0_countries.zip"
NE_URL = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"


@lru_cache(maxsize=1)
def countries():
    """GeoDataFrame: iso3, name, continent, subregion, geometry (EPSG:4326)."""
    import geopandas as gpd

    g = gpd.read_file(NE_ZIP)
    iso = g["ISO_A3_EH"].where(g["ISO_A3_EH"] != "-99", g["ADM0_A3"])
    out = gpd.GeoDataFrame(
        {"iso3": iso, "name": g["NAME"], "continent": g["CONTINENT"], "subregion": g["SUBREGION"]},
        geometry=g.geometry,
        crs=g.crs,
    )
    # a few ISO codes have several polygons (e.g. dependencies) -> dissolve to one row per iso3
    return out.dissolve(by="iso3", aggfunc="first").reset_index()


def country_table() -> pd.DataFrame:
    c = countries()
    rp = c.geometry.representative_point()
    return pd.DataFrame(
        {"iso3": c.iso3, "name": c.name, "continent": c.continent, "subregion": c.subregion, "lat": rp.y, "lon": rp.x}
    )


def reverse_geocode(lat: np.ndarray, lon: np.ndarray, max_km: float = 75.0) -> np.ndarray:
    """Modern ISO3 for each point; points off-shore are snapped to the nearest country within max_km."""
    import geopandas as gpd

    c = countries()[["iso3", "geometry"]]
    pts = gpd.GeoDataFrame({"i": np.arange(len(lat))}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    hit = gpd.sjoin(pts, c, how="left", predicate="within").drop_duplicates("i").set_index("i")["iso3"]
    out = hit.reindex(np.arange(len(lat))).to_numpy(dtype=object)
    miss = pd.isna(out)
    if miss.any():  # nearest in an equal-distance projection
        m = pts[miss].to_crs("EPSG:8857")
        near = gpd.sjoin_nearest(m, c.to_crs("EPSG:8857"), how="left", max_distance=max_km * 1000)
        near = near.drop_duplicates("i").set_index("i")["iso3"]
        out[np.where(miss)[0]] = near.reindex(np.where(miss)[0]).to_numpy(dtype=object)
    return out
