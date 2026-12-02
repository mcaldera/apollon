"""Phase 3 exit check for any trained teacher: does it beat the frozen-backbone probes and the baselines?

Compares runs/teacher/<name>/test.json with the probe_geo + audit_geo_shortcuts results of the *same backbone on
the same Wikidata version and photo filter* (so a new backbone or data version is compared fairly), the label
prior and race7->geo baselines, and the Stage-A FairFace probe. With --against <other teacher> it also compares
two teachers (FairFace always; geo only if both use the same Wikidata version), e.g. a candidate vs the release.

Writes reports/phase3_exit_<name>.md. Needs calibrate.py predict to have run (for calib_meta.json).

uv run python scripts/phase3_exit.py [<name>] [--against <name>]      # name defaults to configs/release.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from apollon import paths
from apollon.release import load_release

# (metric, higher is better, tie tolerance)
GEO = [
    ("country/acc", True, 0.0025),
    ("country/top5", True, 0.0025),
    ("subregion/acc", True, 0.0025),
    ("continent/acc", True, 0.0025),
    ("geo/median_km", False, 5.0),
    ("geo/acc@750km", True, 0.0025),
    ("geo/acc@2500km", True, 0.0025),
]
FF = [("race/acc", True, 0.0025), ("gender/acc", True, 0.0025), ("age/acc", True, 0.0025)]
MODES = {"full": "face + context", "faceonly": "face only", "context": "context only (audit view)"}


def run_info(name: str) -> dict:
    rundir = paths.RUNS / "teacher" / name
    meta_f = rundir / "calib_meta.json"
    if not meta_f.exists():
        sys.exit(f"{meta_f} missing: run `scripts/calibrate.py predict {name}` first")
    meta = json.loads(meta_f.read_text())
    return {"name": name, "test": json.loads((rundir / "test.json").read_text()), "cfg": meta["cfg"],
            "wiki_dataset": meta["wiki_dataset"]}  # fmt: skip


def probe_dir(wiki_dataset: str, max_nonphoto: float | None) -> Path:
    d = paths.RUNS / ("probes_geo" if wiki_dataset == "wikidata" else f"probes_geo_{wiki_dataset}")
    return d if max_nonphoto is None else d.with_name(f"{d.name}_photo{max_nonphoto:g}")


def mark(a: float, b: float, higher: bool, tol: float) -> str:
    d = a - b if higher else b - a
    return "≈" if abs(d) <= tol else ("✓" if d > 0 else "✗")


def fmt(metric: str, v: float) -> str:
    return f"{v:,.0f} km" if metric.endswith("_km") else f"{100 * v:.1f}"


def table(rows: list[tuple[str, dict, dict]], metrics, ref_label: str) -> tuple[str, bool]:
    """rows: (label, teacher metrics, reference metrics). Returns markdown and 'no ✗'."""
    lines = [f"| | metric | teacher | {ref_label} | |", "|---|---|---|---|---|"]
    ok = True
    for label, t, r in rows:
        for m, hi, tol in metrics:
            if m not in t or m not in r:
                continue
            s = mark(t[m], r[m], hi, tol)
            ok &= s != "✗"
            lines.append(f"| {label} | {m} | {fmt(m, t[m])} | {fmt(m, r[m])} | {s} |")
    return "\n".join(lines), ok


def strip(d: dict, prefix: str) -> dict:
    return {k.removeprefix(prefix): v for k, v in d.items() if k.startswith(prefix)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default=None)
    ap.add_argument("--against", default=None, help="another teacher run to compare with (default: the release)")
    args = ap.parse_args()
    release = load_release()
    name = args.name or release.teacher
    cand = run_info(name)
    cfg, t = cand["cfg"], cand["test"]
    bb = cfg["backbone"]
    pdir = probe_dir(cand["wiki_dataset"], cfg["data"].get("max_nonphoto"))
    audit_f = pdir / f"audit_{bb}.json"
    out, checks = [], {}

    out.append(f"# Phase 3 exit check: {name}\n")
    out.append(f"Backbone `{bb}`, Wikidata `{cand['wiki_dataset']}` (photo filter {cfg['data'].get('max_nonphoto')}), "
               f"best epoch {t.get('best_epoch')}. Test: Wikidata `test` split and FairFace validation. Baselines "
               f"from `{pdir.relative_to(paths.RUNS)}`. ✓ better, ≈ within 0.25 pt / 5 km, ✗ worse.\n")

    # 1. frozen probe of the same backbone, per input mode
    probe = json.loads((pdir / f"{bb}_mlp.json").read_text())
    audit = json.loads(audit_f.read_text()) if audit_f.exists() else {}
    out.append("## 1. Teacher vs frozen-backbone probe (same input view)\n")
    views = (("faceonly", audit.get(f"{bb}_faceonly")), ("full", probe), ("context", audit.get(f"{bb}_context")))
    for mode, ref in views:
        if ref is None:
            out.append(f"*{MODES[mode]}: no probe result (run audit_geo_shortcuts.py)*\n")
            continue
        md, ok = table([(MODES[mode], strip(t, f"wiki_{mode}/"), ref)], GEO, f"{bb} probe")
        if mode != "context":
            checks[f"beats probe, {MODES[mode]}"] = ok
        out.append(md + "\n")
        if mode == "context":
            out.append("*Not a check. With the face grayed out, lower than the probe means the teacher leans less on "
                       "the background than a frozen model does (what context masking is for).*\n")

    # 2. trivial baselines
    out.append("## 2. Teacher (face only) vs trivial baselines\n")
    base_ok = True
    for b in ("prior", "race7_mlp"):
        f = pdir / f"{b}.json"
        if f.exists():
            md, ok = table([("face only", strip(t, "wiki_faceonly/"), json.loads(f.read_text()))], GEO, b)
            base_ok &= ok
            out.append(md + "\n")
    checks["beats label prior and race7→geo"] = base_ok

    # 3. FairFace
    ff_f = paths.RUNS / "probes" / f"fairface_{bb}_mlp.json"
    if ff_f.exists():
        md, ok = table([("FairFace val", strip(t, "ff/"), json.loads(ff_f.read_text()))], FF, f"{bb} probe")
        checks["FairFace: beats probe"] = ok
        out.append("## 3. FairFace validation vs Stage-A probe\n\n" + md + "\n")

    # 4. audit present
    checks["shortcut audit table exists"] = audit_f.exists() and (pdir / f"audit_{bb}_strata.csv").exists()

    # 5. vs another teacher
    other = args.against or (release.teacher if release.teacher != name else None)
    if other:
        o = run_info(other)
        out.append(f"## 4. vs teacher `{other}`\n")
        md, ok = table([("FairFace val", strip(t, "ff/"), strip(o["test"], "ff/"))], FF, other)
        out.append(md + "\n")
        checks[f"FairFace: not below {other}"] = ok
        if o["wiki_dataset"] == cand["wiki_dataset"]:
            rows = [(MODES[m], strip(t, f"wiki_{m}/"), strip(o["test"], f"wiki_{m}/")) for m in ("faceonly", "full")]
            md, ok = table(rows, GEO, other)
            checks[f"geo: beats {other}"] = ok
            out.append(md + "\n")
        else:
            out.append(f"*Geo not compared: `{other}` was trained and tested on `{o['wiki_dataset']}` "
                       "(different label space).*\n")

    out.append("## Checks\n")
    out += [f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in checks.items()]
    if name == release.teacher and release.decision:
        out.append(f"\n## Decision (configs/release.yaml)\n\n{release.decision}")
    report = "\n".join(out) + "\n"
    path = paths.REPO_ROOT / "reports" / f"phase3_exit_{name}.md"
    path.write_text(report)
    print(report)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
