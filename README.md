# Apollon

Face photo → **perceived** ethnicity, gender and age, plus an **ancestry-style geographic density map**.

What makes it different from the paid black-box services:

- **Private by design.** The photo is analysed in memory and discarded right away: it is never written to disk or
  logged, and the page loads no third-party services.
- **Calibrated uncertainty.** Probabilities are temperature-scaled per head (kept only if they lower the calibration
  error), and every head also produces a conformal prediction set with 90% coverage.
- **Mixture map.** Trained on the birthplaces of both the person and their parents.
- **Published shortcut audit.** How much do predictions rely on the face versus hair, clothes, background or photo
  era? The app defaults to **face only** (everything outside the face is grayed out) and explains why.

> Outputs describe visual similarity to the training data. They are **not** a statement about anyone's
> identity, nationality or ancestry.

## Status

The released model is the teacher `teacher_clip_l14_v1`, a multi-task fine-tune of CLIP ViT-L/14 (see
`configs/release.yaml`). It runs on the CPU behind a small FastAPI app. On 2 CPUs (a free Hugging Face Space) one
photo takes about 3.5 s.

Test results on people the model never saw in training:

| | face only (default) | face + surroundings | surroundings only |
|---|---|---|---|
| country, top guess | 26.0% | 33.6% | 22.2% |
| country, top 5 | 52.6% | 61.6% | |
| continent | 72.7% | 76.9% | 68.2% |
| median distance to the birthplace | 1,309 km | 987 km | |

On FairFace validation it scores 78.2% on race, 97.8% on gender and 64.1% on age.
Details: `reports/phase3_exit_teacher_clip_l14_v1.md` and `reports/model_card_teacher_clip_l14_v1.md`.

Small distilled students (ViT-S/16 and MobileNetV4-M) for in-browser inference are trained, but they are parked.
They are still 6–9 points behind the teacher on country.

## Setup

```bash
cp .env.example .env        # all large files go to $APOLLON_DATA_DIR (default /data/tmp/apollon)
uv sync --extra app --extra serve
uv run pytest
```

`data` and `.venv` are symlinks to `/data/tmp/apollon/...`, because the repository disk is small.

## Run the app

```bash
uv run python scripts/export_model.py         # released model -> ONNX bundle in exports/teacher/<name>/
uv run --extra serve uvicorn server.app:app --port 7860

# or as the Hugging Face Docker Space, limited to free-tier CPUs
uv run python scripts/build_space.py          # -> exports/space/<name>/
docker build -t apollon <exports>/space/<name> && docker run --rm --cpus 2 -p 127.0.0.1:7860:7860 apollon
```

How to train, calibrate, release and swap models: `docs/model_lifecycle.md`.

## Layout

- `src/apollon/`: the library code. It covers faces, data, geo, models, training, evaluation and the
  torch-free ONNX runtime (`runtime.py`).
- `scripts/`: command-line entry points for data, training, calibration, export and the Space build.
- `server/`: the web app, which is FastAPI plus a static page in `server/static/`.
- `app/`: development demos, built with Gradio.
- `configs/`: training configs and `release.yaml`, which sets the model the app serves.
- `reports/`: evaluation reports and model cards. `docs/` holds the runbooks.

See `DATASETS.md` for the data sources and their licenses.
