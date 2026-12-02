# Phase 3 exit check: teacher_clip_l14_v1

Backbone `clip_l14`, Wikidata `wikidata_full` (photo filter 0.9), best epoch 2. Test: Wikidata `test` split and FairFace validation. Baselines from `probes_geo_wikidata_full_photo0.9`. ✓ better, ≈ within 0.25 pt / 5 km, ✗ worse.

## 1. Teacher vs frozen-backbone probe (same input view)

| | metric | teacher | clip_l14 probe | |
|---|---|---|---|---|
| face only | country/acc | 26.0 | 24.2 | ✓ |
| face only | country/top5 | 52.6 | 51.1 | ✓ |
| face only | subregion/acc | 48.1 | 45.7 | ✓ |
| face only | continent/acc | 72.7 | 71.4 | ✓ |
| face only | geo/median_km | 1,309 km | 1,480 km | ✓ |
| face only | geo/acc@750km | 34.6 | 31.4 | ✓ |
| face only | geo/acc@2500km | 68.0 | 64.1 | ✓ |

| | metric | teacher | clip_l14 probe | |
|---|---|---|---|---|
| face + context | country/acc | 33.6 | 34.6 | ✗ |
| face + context | country/top5 | 61.6 | 63.0 | ✗ |
| face + context | subregion/acc | 56.2 | 55.6 | ✓ |
| face + context | continent/acc | 76.9 | 77.0 | ≈ |
| face + context | geo/median_km | 987 km | 1,012 km | ✓ |
| face + context | geo/acc@750km | 42.6 | 41.9 | ✓ |
| face + context | geo/acc@2500km | 73.5 | 72.7 | ✓ |

| | metric | teacher | clip_l14 probe | |
|---|---|---|---|---|
| context only (audit view) | country/acc | 22.2 | 25.9 | ✗ |
| context only (audit view) | country/top5 | 45.3 | 50.3 | ✗ |
| context only (audit view) | subregion/acc | 41.5 | 44.3 | ✗ |
| context only (audit view) | continent/acc | 68.2 | 69.3 | ✗ |
| context only (audit view) | geo/median_km | 1,577 km | 1,568 km | ✗ |
| context only (audit view) | geo/acc@750km | 30.2 | 31.5 | ✗ |
| context only (audit view) | geo/acc@2500km | 62.0 | 61.6 | ✓ |

*Not a check. With the face grayed out, lower than the probe means the teacher leans less on the background than a frozen model does (what context masking is for).*

## 2. Teacher (face only) vs trivial baselines

| | metric | teacher | prior | |
|---|---|---|---|---|
| face only | country/acc | 26.0 | 3.2 | ✓ |
| face only | country/top5 | 52.6 | 11.8 | ✓ |
| face only | subregion/acc | 48.1 | 15.4 | ✓ |
| face only | continent/acc | 72.7 | 48.2 | ✓ |
| face only | geo/median_km | 1,309 km | 11,814 km | ✓ |
| face only | geo/acc@750km | 34.6 | 2.0 | ✓ |
| face only | geo/acc@2500km | 68.0 | 5.4 | ✓ |

| | metric | teacher | race7_mlp | |
|---|---|---|---|---|
| face only | country/acc | 26.0 | 14.8 | ✓ |
| face only | country/top5 | 52.6 | 39.0 | ✓ |
| face only | subregion/acc | 48.1 | 39.0 | ✓ |
| face only | continent/acc | 72.7 | 70.1 | ✓ |
| face only | geo/median_km | 1,309 km | 1,910 km | ✓ |
| face only | geo/acc@750km | 34.6 | 21.2 | ✓ |
| face only | geo/acc@2500km | 68.0 | 57.5 | ✓ |

## 3. FairFace validation vs Stage-A probe

| | metric | teacher | clip_l14 probe | |
|---|---|---|---|---|
| FairFace val | race/acc | 78.2 | 77.0 | ✓ |
| FairFace val | gender/acc | 97.8 | 97.6 | ≈ |
| FairFace val | age/acc | 64.1 | 64.2 | ≈ |

## 4. vs teacher `teacher_clip_l14_v0`

| | metric | teacher | teacher_clip_l14_v0 | |
|---|---|---|---|---|
| FairFace val | race/acc | 78.2 | 78.8 | ✗ |
| FairFace val | gender/acc | 97.8 | 98.0 | ≈ |
| FairFace val | age/acc | 64.1 | 64.6 | ✗ |

*Geo not compared: `teacher_clip_l14_v0` was trained and tested on `wikidata` (different label space).*

## Checks

- beats probe, face only: PASS
- beats probe, face + context: FAIL
- beats label prior and race7→geo: PASS
- FairFace: beats probe: PASS
- shortcut audit table exists: PASS
- FairFace: not below teacher_clip_l14_v0: FAIL

## Decision (configs/release.yaml)

Accepted 2026-12-02 as the teacher for Phase 5 (reports/phase3_exit_teacher_clip_l14_v1.md). It beats the frozen clip_l14 probe on every geo metric in face-only mode (the selection metric and the app default) and on FairFace race, and matches it on gender and age. Accepted shortfalls: about 1 point behind the probe on country top-1/top-5 with face + context, and 0.5-0.6 points below teacher v0 on FairFace race and age. Not retrained for now; a better teacher can replace it later through this file.
