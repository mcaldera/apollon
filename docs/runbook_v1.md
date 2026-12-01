# Runbook: full Wikidata data → teacher v1 → Phase 4

This runbook covers the steps from the finished Wikidata download to a calibrated teacher v1. Steps marked **GPU** need the Quadro to be free; check that with `nvidia-smi`. Everything else runs on CPU and can go ahead while the GPU is busy. Run all commands from the repo root.

## Dataset versions

`APOLLON_WIKIDATA` selects the processed Wikidata version. It sets the paths `processed/<v>`, `embeddings/<v>` and `runs/probes_geo_<v>`.

| version | contents | used by |
|---|---|---|
| `wikidata` (default) | 98k faces from the Nov 27 partial download | teacher v0, Stage A probes, shortcut audit |
| `wikidata_full` | everything from the finished download | teacher v1 onward |

The v0 artifacts stay untouched. That matters because v0's class indices and geocells only make sense against its own `meta.parquet`. `scripts/calibrate.py` refuses to run if the version you set doesn't match the checkpoint's.

## 0. Download (running)

```bash
tr '\r' '\n' < data/raw/wikidata/download.log | tail -1          # progress
pgrep -af wikidata_download                                      # still alive?
```

The download resumes after a reboot or a kill, because finished files are skipped. To restart it:

```bash
setsid nohup uv run python scripts/wikidata_download.py --cap 6000 --workers 2 \
  >> data/raw/wikidata/download.log 2>&1 < /dev/null &
```

## A. v0: Phase 4 calibration (can run before or after B)

1. **GPU, about 5 min:** compute softmax outputs on the Wikidata `calib` split and the FairFace holdout.
   ```bash
   APOLLON_WIKIDATA=wikidata uv run python scripts/calibrate.py predict teacher_clip_l14_v0
   ```
2. **CPU:** fit temperatures and conformal sets, then evaluate on test. This writes `checkpoints/teacher/teacher_clip_l14_v0/calibration.json` and `reports/phase4_teacher_clip_l14_v0.md`.
   ```bash
   APOLLON_WIKIDATA=wikidata uv run python scripts/calibrate.py fit teacher_clip_l14_v0
   ```

**Preview.** A CPU dry run used half of v0's test set as a stand-in calib set:
- Temperature scaling fixes most of the ECE. For example, age goes from 0.29 to 0.03: DLDL left the age head underconfident, and T=0.27 corrects it.
- Marginal coverage lands at about 0.89–0.90 for every head.
- Marginal 90% sets cover only about 77% of African-born people. Class-conditional sets bring every group with at least 30 test samples to 0.84 or more.

## B. Full data → teacher v1

```bash
export APOLLON_WIKIDATA=wikidata_full
```

1. **CPU:** detect and align all downloaded portraits, after the download has finished. At its peak this writes about 70 GB to `processed/wikidata_full`.
   ```bash
   uv run python scripts/prep_wikidata.py --workers 64
   ```
2. **GPU, about 1 h:** compute CLIP-L/14 embeddings. The filter, the probes and the audit all need them.
   ```bash
   uv run python scripts/embed.py --dataset wikidata --backbones clip_l14
   ```
3. **CPU:** run the photo/artwork filter.
   ```bash
   uv run python scripts/filter_portraits.py --grids
   ```
   Look at `runs/photo_filter_wikidata_full/grid_*.jpg`. The default threshold is 0.9 (`data.max_nonphoto`). Below 0.9 the excluded rows are mostly real photos (see `src/apollon/data/photo_filter.py`).
4. **GPU, fast:** refit the geocells on the filtered train set and run the probe baselines. These include the label prior and race7→geo, so v1 has something to beat on the same data.
   ```bash
   uv run python scripts/probe_geo.py --backbones clip_l14 --heads mlp --max-nonphoto 0.9
   ```
   This writes `processed/wikidata_full/geocells_k1000_photo0.9.json`, which `train_teacher` loads.
5. **GPU:** run the shortcut audit, which embeds face-only and context-only variants.
   ```bash
   uv run python scripts/audit_geo_shortcuts.py --backbone clip_l14 --max-nonphoto 0.9
   ```
6. **GPU, about 24 h:** train teacher v1. v0 took about 8 h for 98k faces at 10 epochs, and this is about 3× the data. Set `epochs=6` to bring it down to about 15 h.
   ```bash
   mkdir -p data/runs/teacher/teacher_clip_l14_v1
   setsid nohup uv run python scripts/train_teacher.py configs/teacher_clip_l14_v1.yaml \
     > data/runs/teacher/teacher_clip_l14_v1/train.log 2>&1 < /dev/null &
   ```
7. **GPU, then CPU:** Phase 4 for v1.
   ```bash
   uv run python scripts/calibrate.py predict teacher_clip_l14_v1
   uv run python scripts/calibrate.py fit teacher_clip_l14_v1
   ```

## Phase 3 exit check (v1)

The plan's verification criteria for v1 on `wikidata_full` test:
- It beats the step-4 probes on country top-1/top-5, region accuracy, median km and % within 750/2500 km. Selection uses face-only.
- It beats the label prior and race7→geo.
- The audit table is filled in.

On FairFace validation, v1 should not fall below v0 (race 78.8, gender 98.0, age 64.6).

## After that

- **Phase 4 (done when):** ECE drops and coverage is 90 ± 2% (`reports/phase4_*.md` has PASS/FAIL lines). Then write the model card.
- **Phase 5:** distill the student, export to ONNX and quantize, check JS/Python alignment parity, then build the static web app. `calibration.json` holds what the browser needs: temperatures, qhat and the geocell HDR mass level for the map contour.
