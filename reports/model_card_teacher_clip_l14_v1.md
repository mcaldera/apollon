# Model card: teacher_clip_l14_v1

*Generated 2026-12-02 by `scripts/model_card.py` from the run's artifacts.* **This is the released teacher** (`configs/release.yaml`).

## Summary

A multi-task image model that looks at one aligned face crop and outputs **perceived** attributes: race (7 FairFace
categories), gender (2), age (9 bins), and a **geographic similarity distribution**, meaning where the Wikidata people who
look most similar were born (continent, UN subregion, 195 countries, and 969 geocells for the map).
It is the *teacher* of the Apollon project. The browser app will run a smaller student distilled from it (Phase 5).

**It does not identify people, and it does not determine anyone's ancestry, ethnicity or nationality.** Every output is
statistical resemblance to labeled training images.

## Model details

| | |
|---|---|
| Architecture | `clip_l14`: ViT-L-14 (open_clip, pretrained `openai`, MIT license), fully fine-tuned, plus one linear head per task |
| Parameters | 305 M |
| Input | 224×224 RGB. YuNet face detection → 5-point similarity alignment ("loose" crop with hair and shoulders) → center crop. **Face-only** mode grays out everything outside a fixed inner-face ellipse |
| Outputs | softmax per head; temperature-scaled; 90% conformal prediction sets (class-conditional LAC) |
| Training | 6 epochs planned, **best epoch 2** selected on Wikidata val (faceonly score), EMA weights. Layer-wise LR decay 0.8, lr 5e-05, label smoothing 0.1 |
| Context masking | each Wikidata/FairFace training image is face-only with p = 0.5 |
| Geo targets | geocell target = 0.5 own birthplace + 0.25 father's + 0.25 mother's birthplace when known (ancestry mixture), spatially smoothed |
| Code / config | `scripts/train_teacher.py`, config `configs/teacher_clip_l14_v1.yaml`; checkpoint `checkpoints/teacher/teacher_clip_l14_v1/` |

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
| FairFace | perceived race / gender / age (annotator labels) | 86,744 train (10% held out for calibration), 10,954 validation = test | CC BY 4.0 |
| Wikidata + Wikimedia Commons (`wikidata_full`) | birthplace (+ parents' birthplaces), people born ≥ 1900 | 224,758 train / 14,098 val / 14,303 calib / 28,078 test people | data CC0, images per file |

- Wikidata splits are **by person**. Portraits that the CLIP photo filter flags as paintings, drawings or sculptures (score
  > 0.9) are excluded (2,594 rows). Countries with fewer than
  30 people are pooled into `OTHER`. Training samples are drawn with weight 1/√(people per country).
- **Composition of the geo training set by birth continent:**
  Europe 48.7%, Asia 24.2%, North America 8.8%, South America 8.5%, Africa 6.5%, Oceania 3.1%, Seven seas (open ocean) 0.1%. By sex: male 73.8%, female 25.7%, other/unknown 0.6%.
- Sources, licenses and download etiquette are in `DATASETS.md`.

## Evaluation

Wikidata `test` split (28,078 people, never used for training, selection or calibration) and FairFace
validation (10,954 images).

### Geography (Wikidata test)

| input | country top-1 | country top-5 | subregion | continent | median km | within 750 km | frozen probe country / km |
|---|---|---|---|---|---|---|---|
| face only (app default) | 26.0 | 52.6 | 48.1 | 72.7 | 1,309 | 34.6 | 24.2 / 1,480 |
| face + context | 33.6 | 61.6 | 56.2 | 76.9 | 987 | 42.6 | 34.6 / 1,012 |
| context only (face grayed out; audit view) | 22.2 | 45.3 | 41.5 | 68.2 | 1,577 | 30.2 | 25.9 / 1,568 |

Chance level (label prior): country 3.2%, median error 11,814 km. "Frozen probe" is the
same backbone with frozen weights and an MLP head trained on the same data, which is the bar the fine-tuned teacher has to clear.
Full comparison: `reports/phase3_exit_teacher_clip_l14_v1.md`.

### FairFace (validation)

race 78.2%, gender 97.8%, age bin 64.1% (±1 bin 98.1%).

## Performance across groups

### Geography by true birth continent

| group | n | country acc, face only | median km, face only | country acc, face + context | median km, face + context |
|---|---|---|---|---|---|
| Africa | 1830 | 18.5 | 2,225 | 24.2 | 1,749 |
| Asia | 6975 | 44.3 | 983 | 53.4 | 718 |
| Europe | 13537 | 18.4 | 999 | 24.9 | 795 |
| North America | 2459 | 23.0 | 6,161 | 32.0 | 4,248 |
| Oceania | 863 | 27.9 | 11,865 | 40.8 | 3,443 |
| South America | 2385 | 23.5 | 4,651 | 31.2 | 2,684 |

### Geography by photo and person strata

| group | n | country acc, face only | median km, face only | country acc, face + context | median km, face + context |
|---|---|---|---|---|---|
| color photo | 22306 | 25.9 | 1,343 | 33.6 | 1,007 |
| grayscale photo | 5772 | 26.3 | 1,183 | 33.5 | 926 |
| born 1900–1939 | 5807 | 21.9 | 1,361 | 28.6 | 1,024 |
| born 1940–1959 | 6705 | 25.2 | 1,312 | 32.5 | 1,015 |
| born 1960–1979 | 7858 | 27.6 | 1,241 | 35.4 | 961 |
| born 1980–2025 | 7708 | 28.1 | 1,320 | 36.5 | 966 |
| male | 20650 | 26.1 | 1,267 | 34.0 | 944 |
| female | 7291 | 25.7 | 1,433 | 32.3 | 1,135 |

### FairFace by (annotated) race

| group | n | race acc | gender acc | age acc | age ±1 bin |
|---|---|---|---|---|---|
| East Asian | 1550 | 80.5 | 97.8 | 66.6 | 98.6 |
| Indian | 1516 | 79.6 | 98.5 | 65.0 | 98.6 |
| Black | 1556 | 91.6 | 96.7 | 60.8 | 97.7 |
| White | 2085 | 77.6 | 97.8 | 65.6 | 98.3 |
| Middle Eastern | 1209 | 84.9 | 98.8 | 62.4 | 98.5 |
| Latino_Hispanic | 1623 | 66.8 | 98.3 | 63.5 | 97.8 |
| Southeast Asian | 1415 | 68.0 | 97.1 | 64.3 | 97.3 |

### FairFace by (annotated) gender

| group | n | race acc | gender acc | age acc | age ±1 bin |
|---|---|---|---|---|---|
| Male | 5792 | 78.9 | 97.5 | 64.4 | 98.4 |
| Female | 5162 | 77.5 | 98.2 | 63.8 | 97.8 |

## Calibration and uncertainty

Temperatures and conformal thresholds are fit on held-out calibration data (the Wikidata `calib` split and the FairFace
holdout) and evaluated on test. A temperature is applied only when it lowers calibration-split ECE in ≥ 90% of bootstrap
resamples; otherwise T = 1. The app shows the 90% sets: the label is in the set about 90% of the time. Sets are
class-conditional by continent (geo) or race (FairFace), so coverage holds per group, not only on average.

| head | T | ECE before → after | 90% set coverage | mean set size | worst group (coverage) |
|---|---|---|---|---|---|
| wiki_full/continent | 1.00 | 0.021 → 0.021 | 0.895 | 2.3 | Europe (0.892) |
| wiki_full/subregion | 1.00 | 0.031 → 0.031 | 0.899 | 5.0 | North America (0.892) |
| wiki_full/country | 1.00 | 0.029 → 0.029 | 0.899 | 27.7 | Oceania (0.884) |
| wiki_full/geocell | 1.17 | 0.023 → 0.018 | 0.902 | 148.3 | Oceania (0.896) |
| wiki_faceonly/continent | 1.00 | 0.016 → 0.016 | 0.902 | 2.9 | Africa (0.888) |
| wiki_faceonly/subregion | 1.02 | 0.057 → 0.049 | 0.902 | 6.7 | Oceania (0.891) |
| wiki_faceonly/country | 1.03 | 0.044 → 0.033 | 0.898 | 36.9 | Oceania (0.869) |
| wiki_faceonly/geocell | 1.23 | 0.036 → 0.014 | 0.904 | 207.1 | Oceania (0.895) |
| fairface/race | 1.00 | 0.020 → 0.020 | 0.895 | 1.4 | Southeast Asian (0.880) |
| fairface/gender | 0.60 | 0.048 → 0.004 | 0.897 | 0.9 | Black (0.810) |
| fairface/age | 0.28 | 0.287 → 0.028 | 0.904 | 2.0 | Black (0.884) |

When a head is more accurate than the 90% target, conformal sets can be **empty** for unsure inputs (here: fairface/gender 9.6% of test images). Inference never shows an empty set; it falls back to the top-1 class, which only makes the set more conservative.

Full tables (both LAC and APS sets, marginal and class-conditional): `reports/phase4_teacher_clip_l14_v1.md`.

## Shortcut audit

The geo signal in a portrait is not only in the face. Background, clothing, photo style and era also carry it. The
"context only" row above grays the face out completely: the model still places people this well from the
background alone. That is why **face only** is the app's default and the view used for model selection. The teacher was
trained with context masking, and the frozen-probe column shows how a model without it relies on context. Photo era and
colour were checked separately (strata table above). With the face grayed out the teacher reaches 22.2% country accuracy versus 25.9% for the frozen probe: lower, so context masking made it lean less on the background. See `scripts/audit_geo_shortcuts.py` and the W&B `geoaudit-*` runs.

## Limitations and biases

- **Who is in Wikidata.** The geo labels come from *notable* people: politicians, athletes, artists, scientists.
  Europe is the largest group (48.7%); Africa and Oceania are the smallest (6.5% and 3.1%), even after capping each birth country. Most are men, and many photos are formal portraits.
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

Accepted 2026-12-02 as the teacher for Phase 5 (reports/phase3_exit_teacher_clip_l14_v1.md). It beats the frozen clip_l14 probe on every geo metric in face-only mode (the selection metric and the app default) and on FairFace race, and matches it on gender and age. Accepted shortfalls: about 1 point behind the probe on country top-1/top-5 with face + context, and 0.5-0.6 points below teacher v0 on FairFace race and age. Not retrained for now; a better teacher can replace it later through this file.

## Reproduce

```bash
APOLLON_WIKIDATA=wikidata_full uv run python scripts/train_teacher.py configs/teacher_clip_l14_v1.yaml
APOLLON_WIKIDATA=wikidata_full uv run python scripts/calibrate.py predict teacher_clip_l14_v1
APOLLON_WIKIDATA=wikidata_full uv run python scripts/calibrate.py fit teacher_clip_l14_v1
uv run python scripts/phase3_exit.py teacher_clip_l14_v1
uv run python scripts/model_card.py teacher_clip_l14_v1
```
