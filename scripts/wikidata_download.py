"""Step 3: select a stratified subset of Wikidata people and download their portrait thumbnails.

Wikimedia robot policy (https://w.wiki/4wJS), media rules we follow:
  - descriptive User-Agent with contact info (APOLLON_CONTACT in .env)
  - total concurrency <= 2, total bandwidth < 25 Mbps
  - standard thumbnail sizes only (500px); originals only if the image is smaller than that
  - honor 429 Retry-After
Resumable: files that exist are skipped; permanent failures are logged and not retried.

uv run python scripts/wikidata_download.py --cap 6000 [--workers 2] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from apollon import paths
from apollon.data.wikidata import RAW_DIR, media_user_agent, thumb_url

THUMBS = RAW_DIR / "thumbs"
FAIL_LOG = RAW_DIR / "download_failures.jsonl"
MAX_MBPS = 20.0  # stay below the 25 Mbps limit


def select(cap: int, min_year: int = 1900, seed: int = 0) -> pd.DataFrame:
    p = pd.read_parquet(RAW_DIR / "people_geo.parquet")
    p = p[(p.birth_year >= min_year) & p.thumb_ok & p.birth_iso3.notna()]
    has_parent = p.father_iso3.notna() | p.mother_iso3.notna()
    capped = p.sample(frac=1.0, random_state=seed).groupby("birth_iso3", group_keys=False).head(cap)
    sel = pd.concat([capped, p[has_parent]]).drop_duplicates("qid")
    # interleave countries so a partial download is already balanced
    sel = sel.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    return sel


def out_path(qid: str):
    return THUMBS / qid[-2:] / f"{qid}.jpg"


class Throttle:
    """Global bandwidth limiter + shared 429 back-off."""

    def __init__(self, mbps: float):
        self.bps = mbps * 1e6 / 8
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.bytes = 0
        self.pause_until = 0.0
        self.n429 = 0

    def wait(self):
        while True:
            with self.lock:
                now = time.monotonic()
                wait = max(self.pause_until - now, self.bytes / self.bps - (now - self.t0))
            if wait <= 0:
                return
            time.sleep(min(wait, 5))

    def add(self, n: int):
        with self.lock:
            self.bytes += n

    def backoff(self, seconds: float):
        with self.lock:
            self.n429 += 1
            self.pause_until = max(self.pause_until, time.monotonic() + seconds)


def fetch(url: str, ua: str, thr: Throttle, tries: int = 6) -> tuple[int, bytes]:
    for k in range(tries):
        thr.wait()
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                b = r.read()
                thr.add(len(b))
                return r.status, b
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                ra = e.headers.get("Retry-After")
                thr.backoff(float(ra) if ra and ra.isdigit() else 10.0 * (k + 1))
                continue
            return e.code, b""
        except Exception:
            time.sleep(5 * (k + 1))
    return -1, b""


def original_url(filename: str) -> str:
    return "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(filename)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=2, help="Wikimedia policy: <= 2")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    assert args.workers <= 2, "Wikimedia robot policy allows at most 2 concurrent media requests"
    ua = media_user_agent()

    sel = select(args.cap)
    sel.to_parquet(RAW_DIR / f"selection_cap{args.cap}.parquet")
    failed = set()
    if FAIL_LOG.exists():
        failed = {json.loads(line)["qid"] for line in FAIL_LOG.read_text().splitlines() if line.strip()}
    todo = [
        r for r in sel[["qid", "image"]].itertuples(index=False) if not out_path(r.qid).exists() and r.qid not in failed
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(
        f"selected {len(sel):,} | already done {len(sel) - len(todo) - len(failed & set(sel.qid)):,} "
        f"| to download {len(todo):,} | UA: {ua.split('(')[0]}(...)"
    )

    thr = Throttle(MAX_MBPS)
    lock = threading.Lock()
    stats = {"ok": 0, "orig": 0, "fail": 0}

    def work(r):
        code, b = fetch(thumb_url(r.image), ua, thr)
        if code != 200:  # e.g. original narrower than 500px -> no 500px thumb; use the original
            code, b = fetch(original_url(r.image), ua, thr)
            if code == 200 and len(b) > 3_000_000:  # don't keep huge originals
                code, b = -2, b""
            if code == 200:
                stats["orig"] += 1
        if code == 200 and b:
            o = out_path(r.qid)
            o.parent.mkdir(parents=True, exist_ok=True)
            tmp = o.with_suffix(".part")
            tmp.write_bytes(b)
            tmp.rename(o)
            stats["ok"] += 1
        else:
            stats["fail"] += 1
            with lock, open(FAIL_LOG, "a") as flog:
                flog.write(json.dumps({"qid": r.qid, "image": r.image, "code": code}) + "\n")

    with ThreadPoolExecutor(args.workers) as ex:
        for _ in tqdm(ex.map(work, todo), total=len(todo), mininterval=30):
            pass
    stats["backoffs"] = thr.n429
    print(stats)


if __name__ == "__main__":
    paths.ensure_dirs()
    main()
