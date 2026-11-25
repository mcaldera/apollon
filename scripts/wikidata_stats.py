"""Step 2: add modern-country/region labels to people.parquet and print the dataset bias report.

uv run python scripts/wikidata_stats.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from apollon.data.wikidata import RAW_DIR, thumb_url
from apollon.geo.countries import country_table, reverse_geocode


def main():
    p = pd.read_parquet(RAW_DIR / "people.parquet")
    p["birth_iso3"] = reverse_geocode(p["lat"].to_numpy(), p["lon"].to_numpy())
    for role in ("father", "mother"):
        m = p[f"{role}_lat"].notna()
        iso = np.full(len(p), None, dtype=object)
        iso[m.to_numpy()] = reverse_geocode(p.loc[m, f"{role}_lat"].to_numpy(), p.loc[m, f"{role}_lon"].to_numpy())
        p[f"{role}_iso3"] = iso
    ct = country_table().set_index("iso3")
    p["continent"] = p["birth_iso3"].map(ct["continent"])
    p["subregion"] = p["birth_iso3"].map(ct["subregion"])
    p["thumb_ok"] = p["image"].map(thumb_url).notna()
    p.to_parquet(RAW_DIR / "people_geo.parquet")

    print(f"total {len(p):,} | no country {p.birth_iso3.isna().mean():.2%} | raster image {p.thumb_ok.mean():.1%}")
    dec = (p["birth_year"] // 10 * 10).clip(1700, 2020)
    print("\nbirth decade (clipped):\n", dec.value_counts().sort_index().to_string())
    q = p[(p.birth_year >= 1900) & p.thumb_ok]
    print(f"\nborn >= 1900 with raster image: {len(q):,}")
    print("\ncontinent (born>=1900):\n", q["continent"].value_counts().to_string())
    print("\nsubregion (born>=1900):\n", q["subregion"].value_counts().to_string())
    vc = q["birth_iso3"].value_counts()
    print(f"\ncountries with >=200 people: {(vc >= 200).sum()} | >=1000: {(vc >= 1000).sum()}")
    print("top 25:\n", vc.head(25).to_string())
    print("\nsex:\n", q["sex"].value_counts(normalize=True).round(3).to_string())
    print(f"\nwith father birthplace: {q.father_iso3.notna().sum():,} | mother: {q.mother_iso3.notna().sum():,}")
    fa = q.father_iso3.notna() & (q.father_iso3 != q.birth_iso3)
    mo = q.mother_iso3.notna() & (q.mother_iso3 != q.birth_iso3)
    print(f"parent born in a different country than child: {(fa | mo).sum():,}")


if __name__ == "__main__":
    main()
