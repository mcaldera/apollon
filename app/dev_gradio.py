"""Local dev demo (prototype). uv run python app/dev_gradio.py [--backbone X --head mlp]

Uploaded images are processed in memory only; nothing is stored.
"""

from __future__ import annotations

import argparse

import cv2
import gradio as gr
import numpy as np

from apollon.infer import ProbePredictor

DISCLAIMER = (
    "**Prototype.** The predictions show *perceived* attributes, based on what annotators labeled in the "
    "FairFace dataset. They describe visual similarity to the training data and are not a statement about "
    "anyone's identity. Images are processed in memory and never stored."
)


def build(pred: ProbePredictor):
    def run(img):
        if img is None:
            return None, [], "Upload an image."
        res = pred.predict(img)
        vis = img.copy()
        gallery, md = [], []
        for i, r in enumerate(res, 1):
            x, y, w, h = r.face.box.astype(int)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 200, 0), max(2, img.shape[1] // 300))
            cv2.putText(vis, str(i), (x, max(0, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 120), (255, 200, 0), 2)
            top = {t: sorted(p.items(), key=lambda kv: -kv[1]) for t, p in r.probs.items()}
            gallery.append((r.crop, f"#{i}: {top['race'][0][0]}, {top['gender'][0][0]}, {top['age'][0][0]}"))
            md.append(f"### Face {i} (detector score {r.face.score:.2f})")
            for t in ("race", "gender", "age"):
                md.append(f"**{t}**: " + " · ".join(f"{k} {v:.0%}" for k, v in top[t][:3]))
        return vis, gallery, "\n\n".join(md) if md else "No face found."

    with gr.Blocks(title="Apollon (dev)") as demo:
        gr.Markdown("# Apollon: dev demo\n" + DISCLAIMER)
        with gr.Row():
            inp = gr.Image(type="numpy", label="Photo")
            out = gr.Image(type="numpy", label="Detected faces")
        gal = gr.Gallery(label="Aligned crops", columns=6, height=220)
        txt = gr.Markdown()
        inp.change(run, inp, [out, gal, txt])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="clip_b16")
    ap.add_argument("--head", default="mlp")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    np.set_printoptions(precision=3)
    build(ProbePredictor(a.backbone, a.head)).launch(server_port=a.port, share=a.share)
