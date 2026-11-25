"""Step 1: pull Wikidata people metadata from QLever into raw TSVs, then build people.parquet.

uv run python scripts/wikidata_query.py
"""

from __future__ import annotations

import re
import time
import urllib.request

import numpy as np
import pandas as pd

from apollon.data.wikidata import PREFIXES, QLEVER, QUERIES, RAW_DIR, USER_AGENT, commons_filename, parse_point


def fetch(name: str, query: str) -> None:
    out = RAW_DIR / f"{name}.tsv"
    if out.exists():
        print(f"[skip] {out}")
        return
    data = urllib.parse.urlencode({"query": PREFIXES + query}).encode()
    req = urllib.request.Request(
        QLEVER, data=data, headers={"User-Agent": USER_AGENT, "Accept": "text/tab-separated-values"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r, open(out.with_suffix(".part"), "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    out.with_suffix(".part").rename(out)
    print(f"[done] {name}: {out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s")


QID = re.compile(r"Q\d+")


def qid(s: pd.Series) -> pd.Series:
    return s.str.extract(r"(Q\d+)>?$", expand=False)


def strip_iri(s: pd.Series) -> pd.Series:
    return s.str.strip("<>")


def year(s: pd.Series) -> pd.Series:
    # '"1952-03-11T00:00:00Z"^^<xsd:dateTime>' -> 1952 ; handles negative years
    return pd.to_numeric(s.str.extract(r'^"?(-?\d{1,4})-', expand=False), errors="coerce")


def build() -> pd.DataFrame:
    read = lambda n: pd.read_csv(RAW_DIR / f"{n}.tsv", sep="\t", dtype=str, quoting=3)  # noqa: E731
    ppl = read("people")
    ppl.columns = [c.lstrip("?") for c in ppl.columns]
    ppl["qid"] = qid(ppl["p"])
    ppl["image"] = strip_iri(ppl["img"]).map(commons_filename)
    ll = ppl["coord"].map(parse_point)
    ppl = ppl[ll.notna()].copy()
    ppl["lat"] = [x[0] for x in ll[ll.notna()]]
    ppl["lon"] = [x[1] for x in ll[ll.notna()]]
    ppl["birth_year"] = year(ppl["dob"].fillna(""))
    ppl["sex"] = qid(ppl["sex"].fillna("")).map({"Q6581097": "male", "Q6581072": "female"}).fillna("other/unknown")
    ppl["birthplace"] = qid(ppl["bp"])
    # one row per person: first image, first birthplace, earliest birth year
    g = ppl.sort_values(["qid", "image"]).groupby("qid", sort=False)
    people = g.agg(
        image=("image", "first"),
        n_images=("image", "nunique"),
        birthplace=("birthplace", "first"),
        n_birthplaces=("birthplace", "nunique"),
        lat=("lat", "first"),
        lon=("lon", "first"),
        birth_year=("birth_year", "min"),
        sex=("sex", "first"),
    ).reset_index()

    cit = read("citizenship")
    cit.columns = [c.lstrip("?") for c in cit.columns]
    cit["qid"], cit["country"] = qid(cit["p"]), qid(cit["c"])
    cit = cit[cit["country"].notna()]
    cit["iso3"] = cit["iso3"].str.strip('"')
    cit = cit.drop_duplicates(["qid", "country"])
    people = people.merge(
        cit.groupby("qid").agg(
            citizenship_qids=("country", list), citizenship_iso3=("iso3", lambda s: sorted(set(s.dropna())))
        ),
        on="qid",
        how="left",
    )

    par = read("parents")
    par.columns = [c.lstrip("?") for c in par.columns]
    par["qid"] = qid(par["p"])
    par["role"] = np.where(par["role"].str.contains("P22"), "father", "mother")
    pll = par["coord"].map(parse_point)
    par = par[pll.notna()].copy()
    par["plat"] = [x[0] for x in pll[pll.notna()]]
    par["plon"] = [x[1] for x in pll[pll.notna()]]
    par = par.drop_duplicates(["qid", "role"])
    for role in ("father", "mother"):
        r = par[par.role == role][["qid", "plat", "plon"]].rename(
            columns={"plat": f"{role}_lat", "plon": f"{role}_lon"}
        )
        people = people.merge(r, on="qid", how="left")

    # images shared by several people (group photos, family portraits) are ambiguous -> drop
    shared = people["image"].map(people["image"].value_counts()) > 1
    people = people[~shared].reset_index(drop=True)
    print(f"people: {len(people):,} (dropped {int(shared.sum()):,} with shared images)")
    return people


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, q in QUERIES.items():
        fetch(name, q)
    people = build()
    people.to_parquet(RAW_DIR / "people.parquet")
    print(people.describe(include="all").T[["count", "unique", "top", "mean"]].to_string())


if __name__ == "__main__":
    main()
