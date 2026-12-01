"""Photo vs. artwork filter for Wikidata P18 portraits (paintings, drawings, engravings, sculptures, coins ...).

Many P18 images of historical people are artworks, not photos. Their "faces" carry the artist's style, not
the person's appearance, so they are label noise for a face -> origin model (and a period/style shortcut).

Zero-shot CLIP ViT-L/14 (OpenAI): the image embeddings already exist (scripts/embed.py, same center crop), so
the filter only needs the text tower and runs on CPU. p_nonphoto = softmax mass on the non-photo prompts.
Rows with p_nonphoto > max_nonphoto are moved to split "excluded" (memmap rows stay aligned).

Checked by eye on the v0 data (98k rows, grids from filter_portraits.py --grids): p_nonphoto > 0.9 is ~94%
real artworks (0.9% of rows); 0.75-0.9 is still ~70% real (studio-lit or tight crops that CLIP calls
"illustration"/"sculpture"), 0.4-0.75 ~90%+ real. Use 0.9. A linear probe on a few hundred hand labels would
do better if the remaining ~0.5% artworks ever matter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from apollon.data.wikidata import OUT_DIR

FILTER_FILE = OUT_DIR / "photo_filter.parquet"
EXCLUDED = "excluded"
LOGIT_SCALE = 100.0  # CLIP's learned temperature

# Several phrasings per class; old black-and-white photos must stay "photo" (they are real faces).
PHOTO_PROMPTS = [
    "a photo of a person's face",
    "a close-up photograph of a person",
    "a black and white photograph of a person",
    "an old vintage photograph of a person",
    "a portrait photo of a man",
    "a portrait photo of a woman",
    "a snapshot of a person",
    "a passport photo",
]
NONPHOTO_PROMPTS = {
    "painting": ["an oil painting of a person", "a painted portrait", "a watercolor portrait"],
    "drawing": ["a pencil drawing of a person", "a sketch of a face", "a charcoal drawing of a person"],
    "engraving": ["an engraving of a person", "an etching of a portrait", "a woodcut print of a person"],
    "sculpture": ["a statue of a person", "a marble bust", "a bronze sculpture of a head", "a wax figure"],
    "coin": ["a coin with a profile of a person", "a medal with a portrait relief"],
    "illustration": ["a cartoon of a person", "a digital illustration of a face", "a caricature"],
    "mosaic": ["a mosaic of a face", "a stained glass window depicting a person", "a fresco of a person"],
}


def prompt_table() -> tuple[list[str], np.ndarray, list[str]]:
    """All prompts, their class index (0 = photo, 1.. = NONPHOTO_PROMPTS order), and the class names."""
    names = ["photo", *NONPHOTO_PROMPTS]
    prompts, cls = list(PHOTO_PROMPTS), [0] * len(PHOTO_PROMPTS)
    for i, ps in enumerate(NONPHOTO_PROMPTS.values(), start=1):
        prompts += ps
        cls += [i] * len(ps)
    return prompts, np.asarray(cls), names


def class_text_embeddings(text_emb: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Prompt ensembling: mean of the normalized prompt embeddings per class, renormalized. (C, D)."""
    t = text_emb / np.linalg.norm(text_emb, axis=1, keepdims=True)
    c = np.stack([t[cls == k].mean(0) for k in range(cls.max() + 1)])
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def score(img_emb: np.ndarray, class_emb: np.ndarray, bs: int = 65536) -> np.ndarray:
    """Class probabilities (N, C) for unnormalized image embeddings."""
    out = []
    for i in range(0, len(img_emb), bs):
        x = img_emb[i : i + bs].astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        z = LOGIT_SCALE * x @ class_emb.T
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        out.append(p / p.sum(1, keepdims=True))
    return np.concatenate(out)


def apply(meta: pd.DataFrame, max_nonphoto: float | None) -> pd.DataFrame:
    """Return meta with non-photo rows moved to split 'excluded'. No-op if max_nonphoto is None."""
    if max_nonphoto is None:
        return meta
    if not FILTER_FILE.exists():
        raise FileNotFoundError(f"{FILTER_FILE} missing; run scripts/filter_portraits.py first")
    f = pd.read_parquet(FILTER_FILE)
    if len(f) != len(meta) or not (f.qid.to_numpy() == meta.qid.to_numpy()).all():
        raise ValueError(f"{FILTER_FILE} does not match meta.parquet (re-run scripts/filter_portraits.py)")
    meta = meta.copy()
    meta.loc[f.p_nonphoto.to_numpy() > max_nonphoto, "split"] = EXCLUDED
    return meta
