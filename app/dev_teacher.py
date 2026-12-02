"""Local dev demo for the fine-tuned teacher (pre-Phase-5; the browser app will use the distilled student).

    uv run --extra app python app/dev_teacher.py [--name <teacher run>] [--port 7861] [--cpu]

The model defaults to the released teacher (configs/release.yaml); face-only is the default view.

Uploaded images are processed in memory only; nothing is stored.
"""

from __future__ import annotations

import argparse

import cv2
import gradio as gr
import numpy as np
import plotly.graph_objects as go

from apollon.infer import TeacherFacePrediction, TeacherPredictor
from apollon.release import load_release

DISCLAIMER = (
    "**Dev demo of the teacher model (not the final app).** All outputs are *perceived* similarity to the "
    "training data: race/gender/age as FairFace annotators labeled faces, and geography as the birthplaces of "
    "Wikidata people (and their parents) who look similar. They are not a statement about anyone's identity "
    "or ancestry. Probabilities are temperature-calibrated; the 90% sets are conformal prediction sets. "
    "Images are processed in memory and never stored."
)


def country_names() -> dict[str, str]:
    try:
        from apollon.geo.countries import country_table

        t = country_table()
        return dict(zip(t.iso3, t.name, strict=True))
    except Exception:  # noqa: BLE001 - names are cosmetic; fall back to ISO3 codes
        return {}


def build(pred: TeacherPredictor, default_mode: str = "faceonly") -> gr.Blocks:
    names = country_names()
    lat, lon = pred.cells.lat, pred.cells.lon

    def nm(head: str, c: str) -> str:
        return names.get(c, c) if head == "country" else c

    def top(r: TeacherFacePrediction, key: str, k: int) -> str:
        p, labels, head = r.probs[key], pred.label(key), key.split("/")[-1]
        o = np.argsort(-p)[:k]
        return " · ".join(f"{nm(head, labels[i])} {p[i]:.0%}" for i in o)

    def conf_set(r: TeacherFacePrediction, key: str, max_show: int = 12) -> str:
        p, s, labels, head = r.probs[key], r.sets[key], pred.label(key), key.split("/")[-1]
        idx = np.flatnonzero(s)
        idx = idx[np.argsort(-p[idx])]
        shown = ", ".join(nm(head, labels[i]) for i in idx[:max_show])
        more = f" … (+{len(idx) - max_show})" if len(idx) > max_show else ""
        return f"{len(idx)} item(s): {shown}{more}"

    def geo_map(r: TeacherFacePrediction, mode: str) -> go.Figure:
        p = r.probs[f"{mode}/geocell"]
        o = np.argsort(-p)
        keep = o[: max(1, int(np.searchsorted(np.cumsum(p[o]), 0.9)) + 1)][:400]  # 90% of the mass
        fig = go.Figure(go.Scattergeo(
            lat=lat[keep], lon=lon[keep], mode="markers",
            marker={"size": 4 + 40 * np.sqrt(p[keep] / p[keep].max()), "color": p[keep], "colorscale": "Viridis",
                    "opacity": 0.75, "line": {"width": 0}, "colorbar": {"title": "p"}},
            text=[f"cell {i}: {p[i]:.2%}" for i in keep], hoverinfo="text",
        ))  # fmt: skip
        fig.update_geos(projection_type="natural earth", showcountries=True, countrycolor="#999",
                        showland=True, landcolor="#f2f2f2")  # fmt: skip
        fig.update_layout(margin={"l": 0, "r": 0, "t": 30, "b": 0}, height=420,
                          title=f"Geocell density ({mode}, cells holding 90% of the mass)")  # fmt: skip
        return fig

    def run(img, mode_label: str):
        if img is None:
            return None, [], "Upload an image.", None
        mode = "faceonly" if mode_label.startswith("Face") else "full"
        res = pred.predict(img)
        vis = img.copy()
        gallery, md = [], []
        for i, r in enumerate(res, 1):
            x, y, w, h = r.face.box.astype(int)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 200, 0), max(2, img.shape[1] // 300))
            cv2.putText(vis, str(i), (x, max(0, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 120), (255, 200, 0), 2)
            gallery += [(r.crop, f"#{i} full input"), (r.crop_faceonly, f"#{i} face-only input")]
            md.append(f"### Face {i} (detector score {r.face.score:.2f})")
            for t in ("race", "gender", "age"):
                md.append(f"**{t}**: {top(r, t, 3)}  \n<small>90% set: {conf_set(r, t)}</small>")
            for m in ("faceonly", "full"):
                md.append(f"#### Geography — {'face + context' if m == 'full' else 'face only'}")
                for h, k in (("continent", 3), ("subregion", 3), ("country", 5)):
                    md.append(f"**{h}**: {top(r, f'{m}/{h}', k)}  \n<small>90% set: {conf_set(r, f'{m}/{h}')}</small>")
        fig = geo_map(res[0], mode) if res else None
        return vis, gallery, "\n\n".join(md) if md else "No face found.", fig

    with gr.Blocks(title="Apollon teacher (dev)") as demo:
        gr.Markdown(f"# Apollon: teacher dev demo (`{pred.name}`, best epoch {pred.epoch})")
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            inp = gr.Image(type="numpy", label="Photo")
            out = gr.Image(label="Detected faces")
        first = "Face only" if default_mode == "faceonly" else "Face + context"
        mode = gr.Radio(["Face only", "Face + context"], value=first, label="Map input (largest face)")
        geo = gr.Plot(label="Geographic density")
        with gr.Row():
            gal = gr.Gallery(label="Model inputs (aligned 224 crops)", columns=4, height=260)
            txt = gr.Markdown()
        inp.change(run, [inp, mode], [out, gal, txt, geo])
        mode.change(run, [inp, mode], [out, gal, txt, geo])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None, help="teacher run (default: configs/release.yaml)")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--cpu", action="store_true", help="run on CPU (slower, leaves the shared GPU alone)")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    p = TeacherPredictor(a.name, device="cpu" if a.cpu else None)
    build(p, load_release().default_geo_mode).launch(server_name="127.0.0.1", server_port=a.port, share=a.share)
