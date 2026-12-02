"""Generate the model card for a trained + calibrated teacher, from its own artifacts only.

Numbers come from runs/teacher/<name>/{test.json,test_probs.npz,calibration_results.json,calib_meta.json},
the probe/audit results of the same backbone and data version, and the dataset metadata. Narrative sections
(intended use, limitations, ...) are shared text below; anything model-specific is computed. Re-run it for any new
teacher, so a swapped-in model always ships with a matching card.

Writes reports/model_card_<name>.md and a copy to checkpoints/teacher/<name>/MODEL_CARD.md. CPU only, ~2 min.

uv run python scripts/model_card.py [<name>]        # name defaults to configs/release.yaml
"""

# ruff: noqa: E501  (the card is a Markdown template: table rows cannot be wrapped)
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

from apollon import paths
from apollon.release import load_release

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))

BIRTH_ERAS = [(1900, 1939), (1940, 1959), (1960, 1979), (1980, 2029)]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default=None)
    args = ap.parse_args()
    release = load_release()
    name = args.name or release.teacher
    rundir, ckdir = paths.RUNS / "teacher" / name, paths.CHECKPOINTS / "teacher" / name
    cmeta = json.loads((rundir / "calib_meta.json").read_text())
    os.environ["APOLLON_WIKIDATA"] = cmeta["wiki_dataset"]  # before anything imports apollon.data.wikidata

    import torch
    from calibrate import ff_labels
    from phase3_exit import probe_dir
    from probe_geo import setup as geo_setup

    from apollon.data.fairface import GENDERS, RACES
    from apollon.geo.geocells import haversine_km
    from apollon.models.backbone import BACKBONES

    cfg = cmeta["cfg"]
    test = json.loads((rundir / "test.json").read_text())
    probs = np.load(rundir / "test_probs.npz")
    calib = json.loads((rundir / "calibration_results.json").read_text())
    ck = torch.load(ckdir / "best.pt", map_location="cpu", weights_only=False)
    n_params = sum(v.numel() for v in ck["model"].values())
    spec = BACKBONES[cfg["backbone"]]

    # ---------------------------------------------------------------- data
    geo = geo_setup(cfg["data"]["min_country"], cfg["data"]["cells"], fit_cells=False,
                    max_nonphoto=cfg["data"].get("max_nonphoto"))  # fmt: skip
    meta, cells = geo.meta, geo.cells
    split_n = meta.split.value_counts()
    te = np.where(meta.split.to_numpy() == "test")[0]
    mt = meta.iloc[te].reset_index(drop=True)
    y = {k: geo.y[k][te] for k in ("continent", "subregion", "country")}
    tr_cont = meta[meta.split == "train"].continent.fillna("unknown").value_counts(normalize=True)
    tr_sex = meta[meta.split == "train"].sex.value_counts(normalize=True)
    ff = ff_labels(cfg)["test"][0]
    n_ff_train = len(pd.read_parquet(paths.PROCESSED / "fairface" / "train.parquet"))

    # ---------------------------------------------------------------- per-group geo
    def geo_rows(groups: pd.Series, order: list[str]) -> pd.DataFrame:
        rows = []
        for g in order:
            m = (groups == g).to_numpy()
            if m.sum() < 30:
                continue
            r = {"group": g, "n": int(m.sum())}
            for mode, lab in (("faceonly", "face only"), ("full", "face + context")):
                pc = probs[f"wiki_{mode}/country"][m].argmax(1)
                yc = y["country"][m]
                ok = yc >= 0
                c = probs[f"wiki_{mode}/geocell"][m].argmax(1)
                km = haversine_km(cells.lat[c], cells.lon[c], mt.lat.to_numpy()[m], mt.lon.to_numpy()[m])
                r[f"country acc, {lab}"] = pct((pc[ok] == yc[ok]).mean())
                r[f"median km, {lab}"] = f"{np.median(km):,.0f}"
            rows.append(r)
        return pd.DataFrame(rows)

    cont_order = [c for c in geo.lab["continent"][0] if c in set(mt.continent)]
    by_cont = geo_rows(mt.continent.fillna("?"), cont_order)
    era = pd.Series("?", index=mt.index)
    for lo, hi in BIRTH_ERAS:
        era[(mt.birth_year >= lo) & (mt.birth_year <= hi)] = f"born {lo}–{min(hi, 2025)}"
    strata = pd.concat([
        geo_rows(pd.Series(np.where(mt.grayscale, "grayscale photo", "color photo")),
                 ["color photo", "grayscale photo"]),
        geo_rows(era, [f"born {lo}–{min(hi, 2025)}" for lo, hi in BIRTH_ERAS]),
        geo_rows(mt.sex.fillna("?"), ["male", "female"]),
    ])  # fmt: skip

    # ---------------------------------------------------------------- per-group FairFace
    pr = {h: probs[f"fairface/{h}"].argmax(1) for h in ("race", "gender", "age")}

    def ff_rows(gcol: str, names: list[str]) -> pd.DataFrame:
        rows = []
        for gi, g in enumerate(names):
            m = ff[gcol] == gi
            rows.append({"group": g, "n": int(m.sum()),
                         "race acc": pct((pr["race"][m] == ff["race"][m]).mean()),
                         "gender acc": pct((pr["gender"][m] == ff["gender"][m]).mean()),
                         "age acc": pct((pr["age"][m] == ff["age"][m]).mean()),
                         "age ±1 bin": pct((np.abs(pr["age"][m] - ff["age"][m]) <= 1).mean())})  # fmt: skip
        return pd.DataFrame(rows)

    ff_by_race, ff_by_gender = ff_rows("race", RACES), ff_rows("gender", GENDERS)

    # ---------------------------------------------------------------- calibration
    crow = []
    for r in calib:
        c = r["lac_classwise"]
        crow.append({"head": r["head"], "T": f"{r['T']:.2f}",
                     "ECE before → after": f"{r['ece_before']:.3f} → {r['ece_after']:.3f}",
                     "90% set coverage": f"{c['coverage']:.3f}", "mean set size": f"{c['size_mean']:.1f}",
                     "worst group (coverage)": f"{c['worst_group']} ({c['worst_group_coverage']:.3f})"})  # fmt: skip
    calib_df = pd.DataFrame(crow)

    # ---------------------------------------------------------------- headline + baselines
    pdir = probe_dir(cmeta["wiki_dataset"], cfg["data"].get("max_nonphoto"))
    audit_f = pdir / f"audit_{cfg['backbone']}.json"
    audit = json.loads(audit_f.read_text()) if audit_f.exists() else {}
    bb = cfg["backbone"]
    hl = []
    views = (("faceonly", "face only (app default)", audit.get(f"{bb}_faceonly")),
             ("full", "face + context", audit.get(bb)),
             ("context", "context only (face grayed out; audit view)", audit.get(f"{bb}_context")))
    for mode, lab, ref in views:
        t = {k.removeprefix(f"wiki_{mode}/"): v for k, v in test.items() if k.startswith(f"wiki_{mode}/")}
        row = {"input": lab, "country top-1": pct(t["country/acc"]), "country top-5": pct(t["country/top5"]),
               "subregion": pct(t["subregion/acc"]), "continent": pct(t["continent/acc"]),
               "median km": f"{t['geo/median_km']:,.0f}", "within 750 km": pct(t["geo/acc@750km"])}  # fmt: skip
        if ref:
            row["frozen probe country / km"] = f"{pct(ref['country/acc'])} / {ref['geo/median_km']:,.0f}"
        hl.append(row)
    headline = pd.DataFrame(hl)
    prior = json.loads((pdir / "prior.json").read_text()) if (pdir / "prior.json").exists() else None

    comp = tr_cont.drop(labels=[c for c in tr_cont.index if c.startswith(("Seven seas", "unknown"))], errors="ignore")
    comp_note = (f"{comp.index[0]} is the largest group ({pct(comp.iloc[0])}%); {comp.index[-2]} and {comp.index[-1]} "
                 f"are the smallest ({pct(comp.iloc[-2])}% and {pct(comp.iloc[-1])}%)")
    ctx_t, ctx_p = test["wiki_context/country/acc"], (audit.get(f"{bb}_context") or {}).get("country/acc")
    ctx_note = "" if ctx_p is None else (
        f" With the face grayed out the teacher reaches {pct(ctx_t)}% country accuracy versus {pct(ctx_p)}% for the "
        f"frozen probe: {'lower, so context masking made it lean less on the background' if ctx_t < ctx_p else 'not lower, so context masking did not reduce its reliance on the background'}.")
    empties = [f"{r['head']} {pct(r['lac_classwise']['empty'])}%" for r in calib if r["lac_classwise"]["empty"] > 0.01]
    empty_note = "" if not empties else (
        "\n\nWhen a head is more accurate than the 90% target, conformal sets can be **empty** for unsure inputs "
        f"(here: {', '.join(empties)} of test images). Inference never shows an empty set; it falls back to the top-1 class, "
        "which only makes the set more conservative.")
    n_countries = len(geo.lab["country"][0]) - ("OTHER" in geo.lab["country"][0])
    date = dt.date.today().isoformat()
    is_release = name == release.teacher
    release_note = " **This is the released teacher** (`configs/release.yaml`)." if is_release else ""

    card = f"""# Model card: {name}

*Generated {date} by `scripts/model_card.py` from the run's artifacts.*{release_note}

## Summary

A multi-task image model that looks at one aligned face crop and outputs **perceived** attributes: race (7 FairFace
categories), gender (2), age (9 bins), and a **geographic similarity distribution**, meaning where the Wikidata people who
look most similar were born (continent, UN subregion, {n_countries} countries, and {len(cells)} geocells for the map).
It is the *teacher* of the Apollon project. The browser app will run a smaller student distilled from it (Phase 5).

**It does not identify people, and it does not determine anyone's ancestry, ethnicity or nationality.** Every output is
statistical resemblance to labeled training images.

## Model details

| | |
|---|---|
| Architecture | `{bb}`: {spec.model_id} ({spec.family}, pretrained `{spec.pretrained}`, {spec.license} license), fully fine-tuned, plus one linear head per task |
| Parameters | {n_params / 1e6:,.0f} M |
| Input | 224×224 RGB. YuNet face detection → 5-point similarity alignment ("loose" crop with hair and shoulders) → center crop. **Face-only** mode grays out everything outside a fixed inner-face ellipse |
| Outputs | softmax per head; temperature-scaled; 90% conformal prediction sets (class-conditional LAC) |
| Training | {cfg['epochs']} epochs planned, **best epoch {test.get('best_epoch')}** selected on Wikidata val ({cfg['select_on']} score), EMA weights. Layer-wise LR decay {cfg['optim']['layer_decay']}, lr {cfg['optim']['lr']}, label smoothing {cfg['label_smoothing']} |
| Context masking | each Wikidata/FairFace training image is face-only with p = {cfg['aug']['p_faceonly']} |
| Geo targets | geocell target = {"0.5 own birthplace + 0.25 father's + 0.25 mother's birthplace when known (ancestry mixture)" if cfg['data']['ancestry_mixture'] else "own birthplace"}, spatially smoothed |
| Code / config | `scripts/train_teacher.py`, config `configs/{name}.yaml`; checkpoint `checkpoints/teacher/{name}/` |

## Intended use

- A **portfolio and educational demo** of calibrated, transparent face-attribute estimation: "which regions do people with
  similar-looking photos in Wikidata come from, and how sure is the model?"
- Running **on-device** (the planned browser app), on a photo the user chose to analyse, with nothing uploaded or stored.
- Research on calibration, conformal prediction and shortcut learning in face models.

## Out of scope (do not use for)

- Identifying a person, or verifying or matching identities.
- Inferring anyone's actual ethnicity, ancestry, nationality, citizenship, immigration status or origin.
- Any decision about a person: hiring, credit, housing, policing, border control, security screening, dating or
  recommendation filters, content moderation.
- Analysing photos of people who did not agree to it, including photos scraped in bulk.
- Children: there is essentially no child data in the geo training set (Wikidata portraits are of notable adults).

## Training data

| Dataset | What it labels | Size used | License |
|---|---|---|---|
| FairFace | perceived race / gender / age (annotator labels) | {n_ff_train:,} train (10% held out for calibration), {len(ff['race']):,} validation = test | CC BY 4.0 |
| Wikidata + Wikimedia Commons (`{cmeta['wiki_dataset']}`) | birthplace (+ parents' birthplaces), people born ≥ 1900 | {split_n.get('train', 0):,} train / {split_n.get('val', 0):,} val / {split_n.get('calib', 0):,} calib / {split_n.get('test', 0):,} test people | data CC0, images per file |

- Wikidata splits are **by person**. Portraits that the CLIP photo filter flags as paintings, drawings or sculptures (score
  > {cfg['data'].get('max_nonphoto')}) are excluded ({split_n.get('excluded', 0):,} rows). Countries with fewer than
  {cfg['data']['min_country']} people are pooled into `OTHER`. Training samples are drawn with weight 1/√(people per country).
- **Composition of the geo training set by birth continent:**
  {", ".join(f"{k} {pct(v)}%" for k, v in tr_cont.items())}. By sex: {", ".join(f"{k} {pct(v)}%" for k, v in tr_sex.items())}.
- Sources, licenses and download etiquette are in `DATASETS.md`.

## Evaluation

Wikidata `test` split ({split_n.get('test', 0):,} people, never used for training, selection or calibration) and FairFace
validation ({len(ff['race']):,} images).

### Geography (Wikidata test)

{md_table(headline)}

Chance level (label prior): country {pct(prior['country/acc']) if prior else '?'}%, median error {f"{prior['geo/median_km']:,.0f}" if prior else '?'} km. "Frozen probe" is the
same backbone with frozen weights and an MLP head trained on the same data, which is the bar the fine-tuned teacher has to clear.
Full comparison: `reports/phase3_exit_{name}.md`.

### FairFace (validation)

race {pct(test['ff/race/acc'])}%, gender {pct(test['ff/gender/acc'])}%, age bin {pct(test['ff/age/acc'])}% (±1 bin {pct(test['ff/age/off_by_one'])}%).

## Performance across groups

### Geography by true birth continent

{md_table(by_cont)}

### Geography by photo and person strata

{md_table(strata)}

### FairFace by (annotated) race

{md_table(ff_by_race)}

### FairFace by (annotated) gender

{md_table(ff_by_gender)}

## Calibration and uncertainty

Temperatures and conformal thresholds are fit on held-out calibration data (the Wikidata `calib` split and the FairFace
holdout) and evaluated on test. A temperature is applied only when it lowers calibration-split ECE in ≥ 90% of bootstrap
resamples; otherwise T = 1. The app shows the 90% sets: the label is in the set about 90% of the time. Sets are
class-conditional by continent (geo) or race (FairFace), so coverage holds per group, not only on average.

{md_table(calib_df)}{empty_note}

Full tables (both LAC and APS sets, marginal and class-conditional): `reports/phase4_{name}.md`.

## Shortcut audit

The geo signal in a portrait is not only in the face. Background, clothing, photo style and era also carry it. The
"context only" row above grays the face out completely: the model still places people this well from the
background alone. That is why **face only** is the app's default and the view used for model selection. The teacher was
trained with context masking, and the frozen-probe column shows how a model without it relies on context. Photo era and
colour were checked separately (strata table above).{ctx_note} See `scripts/audit_geo_shortcuts.py` and the W&B `geoaudit-*` runs.

## Limitations and biases

- **Who is in Wikidata.** The geo labels come from *notable* people: politicians, athletes, artists, scientists.
  {comp_note}, even after capping each birth country. Most are men, and many photos are formal portraits.
- **Accuracy varies strongly by region** (per-continent table). Where many neighbouring countries look alike (e.g.
  Europe), country top-1 is low but the distance error is small. For people born in countries shaped by migration
  (the Americas, Oceania), the face often resembles their ancestors' region rather than their birthplace, so the
  distance error is large: the label is *birthplace*, while the face reflects ancestry.
- **Birthplace is not ancestry.** A label is where a person (and, if known, their parents) was born. Migration, colonial
  history and mixed heritage make that a weak proxy for how someone looks. The model learns visual similarity to a
  population of notable people born somewhere, nothing more.
- **Modern borders.** Countries are today's Natural Earth borders, even for people born in 1900.
- **Perceived categories.** FairFace race and gender are annotators' perceptions in fixed categories (binary gender,
  7 race groups). These are social constructs, and they do not fit many people.
- **Low top-1 accuracy by design.** Country top-1 is about one in four (face only). The outputs are distributions,
  meant to be read as the map and the 90% set, not as a single answer.
- **Out-of-distribution photos.** Selfies, heavy filters, extreme poses, occlusion (masks, sunglasses), very low light,
  children, drawings and AI-generated faces are outside the training distribution. Calibration only holds in-distribution.
- **Context leaks.** In face + context mode, background and clothing influence the result (see the shortcut audit).

## Ethical considerations

Inferring sensitive attributes from faces can be misused for profiling and discrimination. Mitigations in this project:
on-device inference with no image upload or storage; outputs framed as perceived similarity with calibrated uncertainty
instead of a single label; face-only default; a published shortcut audit and per-group results; and this card's
out-of-scope list. The training images are public Wikimedia Commons portraits and FairFace; no images are redistributed with
the model.

## Release decision

{release.decision if is_release and release.decision else "Not the released teacher; see configs/release.yaml."}

## Reproduce

```bash
APOLLON_WIKIDATA={cmeta['wiki_dataset']} uv run python scripts/train_teacher.py configs/{name}.yaml
APOLLON_WIKIDATA={cmeta['wiki_dataset']} uv run python scripts/calibrate.py predict {name}
APOLLON_WIKIDATA={cmeta['wiki_dataset']} uv run python scripts/calibrate.py fit {name}
uv run python scripts/phase3_exit.py {name}
uv run python scripts/model_card.py {name}
```
"""
    out = paths.REPO_ROOT / "reports" / f"model_card_{name}.md"
    out.write_text(card)
    (ckdir / "MODEL_CARD.md").write_text(card)
    print(f"wrote {out} and {ckdir / 'MODEL_CARD.md'}")


if __name__ == "__main__":
    main()
