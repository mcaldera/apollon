"""Aggregate Stage-A probe results into reports/stageA_fairface.md (small, committed to git)."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from apollon import paths
from apollon.data.fairface import RACES
from apollon.models.backbone import BACKBONES


def main():
    rows = []
    for f in sorted((paths.RUNS / "probes").glob("*.json")):
        r = json.loads(f.read_text())
        r.setdefault("dataset", "fairface (native crops)" if r["backbone"] == "fairface_res34" else "fairface")
        rows.append(r)
    df = pd.DataFrame(rows)
    df["crop"] = df.apply(
        lambda r: "native" if r["head"] == "native" else ("tight" if "tight" in r["dataset"] else "loose"), axis=1
    )
    df["license"] = df["backbone"].map(lambda b: BACKBONES[b].license if b in BACKBONES else "CC BY 4.0 (FairFace)")
    cols = {
        "backbone": "backbone",
        "head": "head",
        "crop": "crop",
        "race/acc": "race acc",
        "race/macro_f1": "race F1",
        "race/ece": "race ECE",
        "gender/acc": "gender acc",
        "gender/worst_group_acc": "gender worst-group",
        "age/acc": "age acc",
        "age/off_by_one": "age ±1 bin",
        "license": "license",
    }
    t = df[list(cols)].rename(columns=cols).sort_values("race acc", ascending=False)
    pct = ["race acc", "race F1", "gender acc", "gender worst-group", "age acc", "age ±1 bin"]
    for c in pct:
        t[c] = (t[c] * 100).map("{:.1f}".format)
    t["race ECE"] = t["race ECE"].map("{:.3f}".format)

    best = df[df["backbone"] != "fairface_res34"].sort_values("race/acc", ascending=False).iloc[0]
    per = pd.DataFrame(
        {
            "race acc": best["race_per_group"],
            "gender acc": best["gender_acc_by_race"],
            "age acc": best["age_acc_by_race"],
        }
    ).loc[RACES]
    per = (per * 100).round(1)

    md = [
        "# Stage A: frozen-backbone probes on FairFace (validation set, 10,954 images)",
        "",
        "Probes: a linear head or a 1-hidden-layer MLP on frozen embeddings, trained jointly on all three "
        "tasks. Weight decay was selected on a 10% split of FairFace-train. FairFace-val was never used for "
        "any choice. The `fairface_res34` rows are the official FairFace model, shown as a baseline.",
        "",
        "Crops: `native` = FairFace's own dlib 0.25 crops; `loose` = our YuNet alignment with context; "
        "`tight` = our YuNet alignment matched to FairFace framing.",
        "",
        t.to_markdown(index=False),
        "",
        f"## Per-group results of the best probe ({best['backbone']} / {best['head']} / {best['crop']})",
        "",
        per.to_markdown(),
        "",
    ]
    out = paths.REPO_ROOT / "reports" / "stageA_fairface.md"
    out.write_text("\n".join(md))
    print(out.read_text())
    return df, t


def log_to_wandb(df: pd.DataFrame, table: pd.DataFrame) -> None:
    """One W&B run per probe result (from the final JSONs) + one summary run with the comparison table."""
    import wandb

    from apollon.tracking import init_run

    try:  # skip results already uploaded (makes the upload resumable)
        api = wandb.Api()
        done = {r.name for r in api.runs(f"{api.default_entity}/apollon") if r.state == "finished"}
    except Exception:
        done = set()
    for _, r in df.iterrows():
        if f"probe-{r['backbone']}-{r['head']}-{r['crop']}" in done:
            continue
        cfg = {
            "backbone": r["backbone"],
            "head": r["head"],
            "crop": r["crop"],
            "dataset": r["dataset"],
            "wd": r.get("wd"),
            "license": r["license"],
        }
        run = init_run(f"probe-{r['backbone']}-{r['head']}-{r['crop']}", cfg, group="stageA-fairface", job_type="probe")
        run.log({k: float(v) for k, v in r.items() if isinstance(k, str) and "/" in k and pd.notna(v)})
        for k in ("race_per_group", "gender_acc_by_race", "age_acc_by_race"):
            if isinstance(r.get(k), dict):
                run.summary[k] = r[k]
        run.finish()
    run = init_run("stageA-summary", {"n_results": len(df)}, group="stageA-fairface", job_type="report")
    run.log({"stageA_fairface": wandb.Table(dataframe=table)})
    run.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wandb", action="store_true", help="log the final results to W&B")
    a = ap.parse_args()
    _df, _t = main()
    if a.wandb:
        log_to_wandb(_df, _t)
