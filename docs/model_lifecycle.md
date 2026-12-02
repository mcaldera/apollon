# Model lifecycle: training, checking and swapping the teacher

The project always has exactly one **released teacher**. It is named in `configs/release.yaml`. The dev demo, Phase 5
distillation and export, and the model card all read it from there, through `apollon.release.load_release()`. To try
another model for one command, set `APOLLON_TEACHER=<run name>`.

A new teacher can use a different backbone, recipe or data version. It replaces the current one in five steps:

```bash
# 0. (new data version only) build it under its own name and fit its probes + audit, so baselines exist
APOLLON_WIKIDATA=<ver> uv run python scripts/prep_wikidata.py ...
APOLLON_WIKIDATA=<ver> uv run python scripts/probe_geo.py --backbones <bb> --heads mlp --max-nonphoto 0.9
APOLLON_WIKIDATA=<ver> uv run python scripts/audit_geo_shortcuts.py --backbone <bb> --max-nonphoto 0.9

# 1. train (new config file; `name` in it becomes the run name)
APOLLON_WIKIDATA=<ver> uv run python scripts/train_teacher.py configs/<name>.yaml

# 2. calibrate: GPU predict, then CPU fit -> checkpoints/teacher/<name>/calibration.json + reports/phase4_<name>.md
APOLLON_WIKIDATA=<ver> uv run python scripts/calibrate.py predict <name>
APOLLON_WIKIDATA=<ver> uv run python scripts/calibrate.py fit <name>

# 3. exit check: vs the frozen probe of the same backbone/data, the baselines, and the current release
uv run python scripts/phase3_exit.py <name>                # -> reports/phase3_exit_<name>.md

# 4. model card                                            # -> reports/model_card_<name>.md + checkpoint copy
uv run python scripts/model_card.py <name>

# 5. release: set `teacher: <name>` and update `decision:` in configs/release.yaml, regenerate step 3 + 4 for the
#    new release, commit the reports. Downstream (student, export, app) is then rebuilt from the new teacher.
```

## What makes a checkpoint swappable

`checkpoints/teacher/<name>/` describes itself completely:

- **`best.pt`** holds the EMA weights, the training config, the label-space sizes, the class names, the geocell file
  and the Wikidata version.
- **`calibration.json`** holds the temperature per head and the conformal thresholds per head. It is what inference and
  the browser need.
- **`MODEL_CARD.md`** is a copy of the generated card.

Inference (`apollon.infer.TeacherPredictor`) reads all of these. It hard-codes nothing about the backbone, the number
of countries or the number of geocells. A model with a different label space, such as more countries from a larger
data version, works without code changes.

## Comparing models fairly

Geo numbers are only comparable within one Wikidata version. Different versions have different countries, geocells
and test people. `phase3_exit.py` therefore always compares a model with the probe *of its own backbone on its own data
version*. It compares two teachers on geo only when they share a data version. FairFace validation is the same
everywhere, so it is always compared.
