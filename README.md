# Apollon

**Face photo → perceived ethnicity, gender and age, plus an ancestry-style map of where similar-looking people were born.**

### ▶ Try it: [huggingface.co/spaces/mcaldera/apollon](https://huggingface.co/spaces/mcaldera/apollon)

The model runs **entirely in your browser** (ONNX Runtime Web, WebGPU with a WASM fallback): the photo never leaves
your device. The first visit downloads the model once (610 MB), after which it is cached.

<p align="center">
  <img src="docs/images/result_hero.png" alt="Result page: continent ring, best-guess country and age, face-only / face + surroundings switch" width="900">
</p>

<p align="center">
  <img src="docs/images/result_map.png" alt="Similarity map: brighter countries hold more of the similar-looking people, with the top matches and the best single guess labelled" width="900">
</p>

<p align="center">
  <img src="docs/images/result_details.png" alt="Breakdown by region and country, and perceived appearance with 90% conformal sets" width="760">
</p>

<sub>Screenshots: the author's own photo, analysed in the hosted Space (face-only mode, the default).</sub>

> Outputs describe **visual similarity** to the training data. They are not a statement about anyone's identity,
> nationality or ancestry.

## Why it's different

Comparable consumer services are paid black boxes that return one confident answer. Apollon is built around the
opposite:

- **Private by design.** Inference happens on-device; no image is uploaded, stored or logged.
- **Calibrated uncertainty.** Every head is temperature-scaled (only when it provably helps) and returns a
  **conformal prediction set with 90% coverage**, checked per group, not only on average.
- **Ancestry mixture map.** Geo targets mix the person's birthplace with their parents' birthplaces, so the map is
  a probability distribution (over 195 countries and 969 geocells), not a single pin.
- **Published shortcut audit.** How much of the geo signal is the face, and how much is hair, clothing, background or
  photo era? Measured, published, and the app defaults to **face only** because of it.
- **Full model card**, per-group results, and an explicit out-of-scope list
  ([reports/model_card_teacher_clip_l14_v1.md](reports/model_card_teacher_clip_l14_v1.md)).

## Results

Released model: `teacher_clip_l14_v1`, a multi-task fine-tune of CLIP ViT-L/14 (305 M parameters).

**Geography**: Wikidata test split, 28,078 people never used for training, model selection or calibration.

| | face only (app default) | face + surroundings | surroundings only (audit) | chance (label prior) |
|---|---|---|---|---|
| country, top-1 | **26.0%** | 33.6% | 22.2% | 3.2% |
| country, top-5 | **52.6%** | 61.6% | 45.3% | 11.8% |
| UN subregion | **48.1%** | 56.2% | 41.5% | 15.4% |
| continent | **72.7%** | 76.9% | 68.2% | 48.2% |
| median distance to birthplace | **1,309 km** | 987 km | 1,577 km | 11,814 km |
| within 750 km | **34.6%** | 42.6% | 30.2% | 2.0% |

The fine-tuned model beats a frozen CLIP ViT-L/14 + MLP probe on every face-only geo metric (country 26.0 vs 24.2,
median 1,309 vs 1,480 km), and a "race → geography" baseline by a wide margin (country 26.0 vs 14.8).

**Perceived attributes**: FairFace validation, 10,954 images.

| | race (7 classes) | gender | age (9 bins) | age ±1 bin |
|---|---|---|---|---|
| Apollon | **78.2%** | **97.8%** | **64.1%** | 98.1% |
| official FairFace ResNet-34 | 72.0% | 94.4% | 60.5% | 96.6% |

**Calibration** (90% target, evaluated on test): every head's conformal coverage lies between 0.895 and 0.904. The age head,
for example, goes from ECE 0.287 to 0.028 after temperature scaling. Full tables:
[reports/phase4_teacher_clip_l14_v1.md](reports/phase4_teacher_clip_l14_v1.md).

**Browser model**: storing the weights in fp16 (computed in fp32) halves the download from 1,220 MB to 610 MB. The
largest probability difference against the fp32 server model is 0.0014, top-1 agrees on ≥ 98.4% of faces for every
head, and accuracy on a 600-image check is identical.

Accuracy differs a lot by region: for people born in the Americas or Oceania, faces often resemble their ancestors'
region rather than their birthplace. The per-continent, per-era, per-gender and per-race tables are in the
[model card](reports/model_card_teacher_clip_l14_v1.md).

## How it works

```
photo ─► YuNet face detection ─► 5-point similarity alignment ─► two views ─┬─► face only (outside of an inner-face ellipse grayed out)
                                                                            └─► face + surroundings
        ─► CLIP ViT-L/14 (fine-tuned) ─► heads: race · gender · age · continent · subregion · 195 countries · 969 geocells
        ─► temperature scaling ─► class-conditional conformal sets (90%) ─► map, breakdown, best guesses
```

**1. Data.**
- **Wikidata + Wikimedia Commons**: people born from 1900 onwards with a portrait and a birthplace (and the parents'
  birthplaces where known), 351k selected and downloaded under Wikimedia's rate limits. After face detection and a
  CLIP zero-shot filter that drops paintings, drawings and sculptures, **281k people** remain, split **by person**
  into 224,758 train / 14,098 val / 14,303 calib / 28,078 test.
- **FairFace**: 86,744 training images (10% held out for calibration) for perceived race, gender and age.
- Countries are pooled below 30 people; training samples are weighted 1/√(people per country) to temper the
  European majority. Sources and licenses: [DATASETS.md](DATASETS.md).

**2. Backbone bake-off.** Frozen linear and MLP probes on 9 backbones (CLIP B/16 and L/14, SigLIP 2, DINOv2, DINOv3,
FaRL) and three crop styles ([reports/stageA_fairface.md](reports/stageA_fairface.md)). CLIP ViT-L/14 won on both
FairFace and geography; a loose crop (hair and shoulders included) beat tighter ones.

**3. Shortcut audit, before training.** On the frozen backbone, the face alone and the surroundings alone (face grayed
out) each placed about 22% of people in the right country, against 31% for the full crop: the background is a
real shortcut. Photo era and colour turned out not to be. Consequences: face-only validation became the model
selection metric, and **context masking** (face-only views for 50% of training images) became an augmentation.
After training, the teacher leans less on surroundings than the frozen probe does (22.2% vs 25.9% country accuracy
with the face grayed out).

**4. Teacher training.** Full fine-tune with layer-wise LR decay (0.8), lr 5e-5, label smoothing 0.1 and EMA weights.
Geo targets are a mixture (0.5 own birthplace + 0.25 father's + 0.25 mother's), spatially smoothed over the geocells.
The best epoch is chosen by the face-only validation score. Code: [scripts/train_teacher.py](scripts/train_teacher.py).

**5. Calibration.** Temperatures are fit on held-out calibration data; a temperature is kept only if it lowers ECE in
≥ 90% of bootstrap resamples. Conformal thresholds (LAC) are fit **per class** (per continent or race), so coverage
holds within groups. For the 969 geocells, the 90% set is the smallest group of cells holding 90% of the probability.

**6. Release gate.** A candidate must beat the frozen probe of the same backbone and data, the trivial baselines and
the current release before it is accepted ([reports/phase3_exit_teacher_clip_l14_v1.md](reports/phase3_exit_teacher_clip_l14_v1.md)).
Models are swappable through [configs/release.yaml](configs/release.yaml); the procedure is in
[docs/model_lifecycle.md](docs/model_lifecycle.md).

**7. Deployment.**
- Export to ONNX, verified against PyTorch (max probability difference 4 × 10⁻⁶). Dynamic int8 quantization was
  tested and **rejected**: it breaks ViT-L/14 (race 77% → 49%, country 27% → 12%).
- The browser build stores weights in fp16 and computes in fp32. The JavaScript port of detection, alignment,
  masking, calibration and conformal sets ([web/local.js](web/local.js)) uses constants generated from the Python
  runtime and is parity-checked against it.
- The Hugging Face Space is static: just HTML, JS and onnxruntime-web. On a CPU-only machine (WASM, 8 threads) one
  photo takes about 3.5 s; WebGPU is used when available.
- A server variant (FastAPI + Docker, same page and same JSON API) is kept as an alternative.

**Distilled students** (ViT-S/16 and MobileNetV4-M, for phones) are trained but parked: on face-only country they reach
19.8% and 17.3%, against 26.0% for the teacher, so for now the browser runs the full teacher.

## Limitations

- Geo labels come from **notable** people on Wikidata: mostly men (74%), half born in Europe, many formal portraits.
- **Birthplace is not ancestry.** Migration and mixed heritage make it a weak proxy for appearance.
- Country top-1 is about one in four by design of the task; read the map and the 90% sets, not a single answer.
- Selfies with filters, heavy occlusion, children, drawings and AI-generated faces are out of distribution.
- FairFace categories (binary gender, 7 race groups) are annotator perceptions and social constructs.
- Not for identification, profiling or any decision about a person. See the model card's out-of-scope list.

## Run it locally

```bash
cp .env.example .env        # large files go to $APOLLON_DATA_DIR (default /data/tmp/apollon)
uv sync --extra app --extra serve
uv run pytest

# server variant: FastAPI on http://localhost:7860
uv run python scripts/export_model.py                     # released model -> ONNX bundle (exports/teacher/<name>/)
uv run --extra serve uvicorn server.app:app --port 7860

# static, in-browser variant (what the hosted Space runs)
uv run python scripts/export_web.py                       # fp16-weight browser model + parity check
uv run python scripts/build_static_space.py               # -> exports/static_space/<name>/
```

Training, calibration, release and swapping models: [docs/model_lifecycle.md](docs/model_lifecycle.md).

## Repository layout

| path | contents |
|---|---|
| [src/apollon/](src/apollon/) | library: face detection and alignment, datasets, geocells, models, training, calibration, metrics, the torch-free ONNX runtime |
| [scripts/](scripts/) | entry points: data download and prep, probes, shortcut audit, training, calibration, release checks, export, Space builds |
| [server/](server/) | FastAPI app and the web page (vanilla JS + d3) |
| [web/](web/) | the in-browser runtime that replaces the server API |
| [configs/](configs/) | training configs and `release.yaml` (which model the app serves) |
| [reports/](reports/) | model card, calibration report, release check, backbone bake-off |
| [tests/](tests/) | unit tests (alignment, geo, calibration, metrics, runtime) |

## Tech stack

PyTorch, open_clip, timm · OpenCV (YuNet) · ONNX, ONNX Runtime (Python and Web: WebGPU / WASM) · FastAPI ·
d3 · uv · Weights & Biases · Hugging Face Hub and Spaces
