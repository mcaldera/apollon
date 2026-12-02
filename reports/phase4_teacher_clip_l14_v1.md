# Phase 4: calibration + conformal sets (teacher_clip_l14_v1)

Wikidata version `wikidata_full`, best epoch 2. Calibration: Wikidata `calib` split and the FairFace-train holdout; evaluation: Wikidata `test` and FairFace validation.

| head | n test | acc | T (fit, P) | ECE before → after | NLL before → after | LAC cov / size | APS cov / size | worst-group cov (APS marginal → classwise) |
|---|---|---|---|---|---|---|---|---|
| wiki_full/continent | 28,078 | 0.769 | 1.00 (0.92, 0.84) | 0.021 → 0.021 | 0.719 → 0.719 | 0.902 / 1.6 | 0.897 / 2.7 | 0.745 (Africa) → 0.888 (South America) |
| wiki_full/subregion | 28,078 | 0.562 | 1.00 (0.97, 0.00) | 0.031 → 0.031 | 1.400 → 1.400 | 0.897 / 3.7 | 0.895 / 6.7 | 0.788 (Africa) → 0.876 (South America) |
| wiki_full/country | 28,078 | 0.336 | 1.00 (1.00, 0.00) | 0.029 → 0.029 | 2.755 → 2.755 | 0.902 / 21.6 | 0.898 / 36.4 | 0.806 (Africa) → 0.886 (North America) |
| wiki_full/geocell | 28,078 | 0.125 | 1.17 (1.17, 1.00) | 0.023 → 0.018 | 4.549 → 4.514 | 0.902 / 135.9 | 0.902 / 155.3 | 0.803 (Africa) → 0.895 (Africa) |
| wiki_faceonly/continent | 28,078 | 0.727 | 1.00 (0.97, 0.13) | 0.016 → 0.016 | 0.846 → 0.846 | 0.901 / 2.0 | 0.901 / 2.9 | 0.693 (Oceania) → 0.888 (Africa) |
| wiki_faceonly/subregion | 28,078 | 0.481 | 1.02 (1.02, 1.00) | 0.057 → 0.049 | 1.636 → 1.636 | 0.904 / 4.9 | 0.901 / 7.2 | 0.763 (Africa) → 0.868 (Oceania) |
| wiki_faceonly/country | 28,078 | 0.260 | 1.03 (1.03, 1.00) | 0.044 → 0.033 | 3.155 → 3.154 | 0.900 / 29.8 | 0.899 / 40.5 | 0.774 (Africa) → 0.869 (Oceania) |
| wiki_faceonly/geocell | 28,078 | 0.095 | 1.23 (1.23, 1.00) | 0.036 → 0.014 | 4.952 → 4.892 | 0.902 / 184.2 | 0.902 / 201.2 | 0.786 (North America) → 0.899 (South America) |
| fairface/race | 10,954 | 0.782 | 1.00 (0.90, 0.60) | 0.020 → 0.020 | 0.658 → 0.658 | 0.896 / 1.4 | 0.900 / 2.7 | 0.723 (Middle Eastern) → 0.877 (Southeast Asian) |
| fairface/gender | 10,954 | 0.978 | 0.60 (0.60, 1.00) | 0.048 → 0.004 | 0.106 → 0.076 | 0.898 / 0.9 | 0.902 / 0.9 | 0.859 (Black) → 0.857 (Black) |
| fairface/age | 10,954 | 0.641 | 0.28 (0.28, 1.00) | 0.287 → 0.028 | 1.153 → 0.884 | 0.898 / 1.9 | 0.897 / 2.0 | 0.877 (Black) → 0.873 (Black) |

Target coverage 0.90. Worst group: true continent (Wikidata) / race (FairFace). T = applied temperature; fit = NLL-optimal T on calib; P = share of calib bootstrap resamples in which the fitted T lowers ECE. The fitted T is applied only if P >= min_p, else T = 1.

## Phase 4 checks
- ECE does not increase after temperature scaling: PASS
- Marginal coverage within ±2% of 90% (LAC and APS, all heads): PASS

Geocell APS sets are the map's highest-density region: the smallest set of cells holding mass ≥ qhat (stored in `calibration.json`).
