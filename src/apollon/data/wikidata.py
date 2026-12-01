"""Wikidata people with portraits: geo labels for the origin map.

Labels per person (Wikidata, CC0):
  - birthplace coordinates (P19 -> P625)        -> main geo target
  - citizenships (P27, ISO3 via P298 when available)
  - parents' birthplace coordinates (P22/P25 -> P19 -> P625) -> ancestry mixture target
  - birth date (P569), sex/gender (P21)
Images: the P18 portrait on Wikimedia Commons (per-file license, stored as attribution).
"""

from __future__ import annotations

import hashlib
import os
import urllib.parse

from apollon import paths

RAW_DIR = paths.RAW / "wikidata"
# Processed-dataset version: processed/<DATASET>, embeddings/<DATASET>, runs/<PROBE_DIR>. Set APOLLON_WIKIDATA
# (e.g. wikidata_full) to build/use a new version without touching the one older checkpoints were trained on.
DATASET = os.environ.get("APOLLON_WIKIDATA", "wikidata")
OUT_DIR = paths.PROCESSED / DATASET
PROBE_DIR = paths.RUNS / ("probes_geo" if DATASET == "wikidata" else f"probes_geo_{DATASET}")
QLEVER = "https://qlever.dev/api/wikidata"
USER_AGENT = "ApollonResearch/0.1 (non-commercial research project; python)"  # for SPARQL (QLever)


def media_user_agent() -> str:
    """User-Agent for upload.wikimedia.org, per the Wikimedia robot / User-Agent policy.

    Contact info is required; it is read from APOLLON_CONTACT (set in the gitignored .env), never hard-coded.
    """
    import os

    contact = os.environ.get("APOLLON_CONTACT", "").strip()
    if not contact:
        raise RuntimeError(
            "Set APOLLON_CONTACT in .env (email, URL or 'User:<wikimedia name>'); "
            "Wikimedia rejects media requests without contact info."
        )
    import sys

    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    return f"ApollonResearchBot/0.1 (non-commercial ML research; {contact}) Python-urllib/{py}"


PREFIXES = """PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wd: <http://www.wikidata.org/entity/>
"""

QUERIES = {
    # one row per (person, image, birthplace) combination; deduplicated later
    "people": """SELECT ?p ?img ?bp ?coord ?dob ?sex WHERE {
  ?p wdt:P31 wd:Q5 ; wdt:P18 ?img ; wdt:P19 ?bp .
  ?bp wdt:P625 ?coord .
  OPTIONAL { ?p wdt:P569 ?dob }
  OPTIONAL { ?p wdt:P21 ?sex }
}""",
    "citizenship": """SELECT ?p ?c ?iso3 WHERE {
  ?p wdt:P31 wd:Q5 ; wdt:P18 ?img ; wdt:P27 ?c .
  OPTIONAL { ?c wdt:P298 ?iso3 }
}""",
    "parents": """SELECT ?p ?role ?par ?coord WHERE {
  ?p wdt:P31 wd:Q5 ; wdt:P18 ?img ; ?role ?par .
  VALUES ?role { wdt:P22 wdt:P25 }
  ?par wdt:P19 ?pbp . ?pbp wdt:P625 ?coord .
}""",
}


def commons_filename(p18_url: str) -> str:
    """'http://commons.wikimedia.org/wiki/Special:FilePath/Foo%20bar.jpg' -> 'Foo_bar.jpg'."""
    name = urllib.parse.unquote(p18_url.rsplit("/", 1)[-1])
    return name.replace(" ", "_")


def thumb_url(filename: str, width: int = 500) -> str | None:
    """Direct upload.wikimedia.org thumbnail URL (avoids the Special:FilePath redirect hop)."""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        return None
    h = hashlib.md5(filename.encode("utf-8")).hexdigest()
    q = urllib.parse.quote(filename)
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{h[0]}/{h[:2]}/{q}/{width}px-{q}"


def parse_point(wkt: str) -> tuple[float, float] | None:
    """'"Point(lon lat)"^^<...wktLiteral>' or 'Point(lon lat)' -> (lat, lon). Ignores non-Earth globes."""
    s = wkt.strip().strip('"')
    i = s.upper().find("POINT(")
    if i < 0 or s.find(")", i) < 0:
        return None
    inner = s[i + 6 : s.index(")", i)]
    try:
        lon, lat = map(float, inner.split())
    except ValueError:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon
