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

# 6. serve: export to an ONNX bundle (checks parity with PyTorch), assemble the Space, test it locally
APOLLON_WIKIDATA=<ver> uv run python scripts/export_model.py <name>   # -> exports/teacher/<name>/
hf upload mcaldera/apollon-teacher <exports>/teacher/<name> . --include bundle.json --include "*.fp32.onnx" --include yunet.onnx
hf repos tag create mcaldera/apollon-teacher v<n>                       # optional: pin it with --hf-revision v<n>
uv run python scripts/build_space.py                                   # -> exports/space/<name>/ (code only)
docker build -t apollon <exports>/space/<name> && docker run --rm -e HF_TOKEN --cpus 2 -p 127.0.0.1:7860:7860 apollon
hf upload mcaldera/apollon <exports>/space/<name> . --repo-type space
```

## Serving

**Where the weights live.** The public Space holds code only. The ONNX bundle is in the model repo
`mcaldera/apollon-teacher` (`hf_repo` in `configs/release.yaml`), which is public but gated with manual approval:
the model card is visible, the files are not. At startup the server downloads `bundle.json`, the detector and the
model into `/tmp/apollon/bundle` (`APOLLON_HF_REPO`, `APOLLON_HF_REVISION`), using the Space secret `HF_TOKEN`, a
fine-grained read token for that repo only. This takes about 50 s per cold start. Never upload weights to a public
Space: files stay in its git history even after they are deleted. `build_space.py` refuses to put an `.onnx` file in
a code-only Space; `--embed-weights` builds the old self-contained container.


The web app is `server/app.py`: FastAPI with a JSON API (`/api/meta`, `/api/predict`) and the static page in
`server/static/`. It runs `apollon.runtime.RuntimePredictor`, which needs only numpy, OpenCV and onnxruntime, no
torch. That keeps the container small (1.7 GB, mostly the fp32 model). The ONNX thread count follows the
container's CPU quota. On 2 CPUs (a free Hugging Face Space) one photo takes about 3.5 s and the process uses
about 2 GB of RAM.

The page uses no third-party services. d3, the Inter font and a simplified Natural Earth world map
(`server/static/{vendor,data}/`) are built by `scripts/build_web_assets.py`. The map's country codes match the
model's labels because both come from the same Natural Earth file.

The teacher ships in **fp32**. Dynamic int8 quantization breaks CLIP ViT-L/14: FairFace race accuracy drops from 77%
to 49% and country from 27% to 12%, and it is not faster on CPU. `export_model.py --int8` repeats that check for a
new model.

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
