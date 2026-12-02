# Phase 4: calibration + conformal sets (teacher_clip_l14_v0)

Wikidata version `wikidata`, best epoch 4. Calibration: Wikidata `calib` split and the FairFace-train holdout; evaluation: Wikidata `test` and FairFace validation.

| head | n test | acc | T | ECE before → after | NLL before → after | LAC cov / size | APS cov / size | worst-group cov (APS marginal → classwise) |
|---|---|---|---|---|---|---|---|---|
| wiki_full/continent | 9,769 | 0.751 | 1.02 | 0.025 → 0.019 | 0.800 → 0.799 | 0.898 / 1.8 | 0.893 / 2.9 | 0.715 (Africa) → 0.844 (Africa) |
| wiki_full/subregion | 9,769 | 0.523 | 1.09 | 0.096 → 0.053 | 1.577 → 1.568 | 0.903 / 4.6 | 0.895 / 7.6 | 0.760 (Africa) → 0.876 (Oceania) |
| wiki_full/country | 9,769 | 0.293 | 1.14 | 0.091 → 0.036 | 3.039 → 3.012 | 0.897 / 29.7 | 0.894 / 37.8 | 0.778 (Africa) → 0.875 (South America) |
| wiki_full/geocell | 9,769 | 0.101 | 1.36 | 0.054 → 0.014 | 4.969 → 4.823 | 0.896 / 174.1 | 0.897 / 190.0 | 0.789 (Africa) → 0.880 (Oceania) |
| wiki_faceonly/continent | 9,769 | 0.707 | 1.08 | 0.047 → 0.018 | 0.938 → 0.932 | 0.894 / 2.2 | 0.899 / 3.1 | 0.704 (Africa) → 0.865 (Africa) |
| wiki_faceonly/subregion | 9,769 | 0.448 | 1.15 | 0.124 → 0.055 | 1.825 → 1.801 | 0.902 / 5.9 | 0.898 / 7.9 | 0.737 (Africa) → 0.856 (Africa) |
| wiki_faceonly/country | 9,769 | 0.219 | 1.20 | 0.116 → 0.042 | 3.437 → 3.386 | 0.900 / 41.7 | 0.898 / 45.1 | 0.778 (Africa) → 0.887 (Asia) |
| wiki_faceonly/geocell | 9,769 | 0.075 | 1.45 | 0.068 → 0.008 | 5.389 → 5.175 | 0.901 / 242.3 | 0.900 / 251.5 | 0.781 (North America) → 0.856 (Oceania) |
| fairface/race | 10,954 | 0.788 | 0.82 | 0.042 → 0.027 | 0.641 → 0.625 | 0.892 / 1.4 | 0.894 / 2.7 | 0.719 (Middle Eastern) → 0.882 (Southeast Asian) |
| fairface/gender | 10,954 | 0.980 | 0.58 | 0.053 → 0.003 | 0.107 → 0.071 | 0.902 / 0.9 | 0.907 / 0.9 | 0.889 (Latino_Hispanic) → 0.895 (Latino_Hispanic) |
| fairface/age | 10,954 | 0.646 | 0.27 | 0.296 → 0.026 | 1.159 → 0.872 | 0.899 / 1.9 | 0.894 / 2.0 | 0.877 (Black) → 0.874 (Black) |

Target coverage 0.90. Worst group: true continent (Wikidata) / race (FairFace).

## Phase 4 checks
- ECE does not increase after temperature scaling: PASS
- Marginal coverage within ±2% of 90% (LAC and APS, all heads): PASS

Geocell APS sets are the map's highest-density region: the smallest set of cells holding mass ≥ qhat (stored in `calibration.json`).
