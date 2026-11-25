# Apollon

Face photo → **perceived** ethnicity, gender and age, plus an **ancestry-style geographic density map**.

What makes it different from the paid black-box services:

- **Runs in the browser.** The photo never leaves the device.
- **Calibrated uncertainty.** Shows conformal prediction sets and highest-density regions on the map.
- **Mixture map.** Trained on the birthplaces of both the person and their parents.
- **Published fairness and shortcut audit.** How much do predictions rely on the face versus hair, clothes, background or photo era?

> Outputs describe visual similarity to the training data. They are **not** a statement about anyone's
> identity, nationality or ancestry.

## Setup

```bash
cp .env.example .env        # all large files go to $APOLLON_DATA_DIR (default /data/tmp/apollon)
uv sync --extra app
uv run pytest
```

`data` and `.venv` are symlinks to `/data/tmp/apollon/...`, because the repository disk is small.

## Layout

- `src/apollon/`: the library code. It covers faces, data, geo, models, training and evaluation.
- `scripts/`: command-line entry points for downloading, preprocessing, embedding and probing.
- `app/`: the development demo, built with Gradio.
- `web/`: the browser app.

See `DATASETS.md` for the data sources and their licenses.
