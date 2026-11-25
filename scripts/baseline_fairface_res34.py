"""Baseline: the official FairFace ResNet-34 (res34_fair_align_multi_7_20190809.pt).

Evaluated on FairFace validation in two ways:
  native  = FairFace's own dlib-aligned 0.25 crops (what the model was trained on)
  ours    = our YuNet-aligned crops (what our probes see)

uv run python scripts/baseline_fairface_res34.py
"""

from __future__ import annotations

import glob
import json

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision

from apollon import paths
from apollon.data.fairface import AGES, RACES, RAW_DIR, load_split
from apollon.eval.metrics import classification_report, off_by_one, per_group_accuracy

# Output order of the official model (race head): index -> our RACES index
FF_RACE_ORDER = ["White", "Black", "Latino_Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]
PERM = [FF_RACE_ORDER.index(r) for r in RACES]  # columns to pick so output matches RACES order

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.inference_mode()
def run(model, imgs_rgb: np.ndarray, bs=256):
    outs = {"race": [], "gender": [], "age": []}
    for i in range(0, len(imgs_rgb), bs):
        x = torch.from_numpy(imgs_rgb[i : i + bs]).cuda().permute(0, 3, 1, 2).float().div(255)
        x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)
        o = model((x - MEAN.cuda()) / STD.cuda()).float()
        outs["race"].append(torch.softmax(o[:, :7], 1)[:, PERM].cpu().numpy())
        outs["gender"].append(torch.softmax(o[:, 7:9], 1).cpu().numpy())
        outs["age"].append(torch.softmax(o[:, 9:18], 1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def report(p, meta, name):
    y = {t: meta[t].values for t in ("race", "gender", "age")}
    res = {"backbone": "fairface_res34", "head": name}
    for t in y:
        res.update(classification_report(p[t], y[t], t))
    res["age/off_by_one"] = off_by_one(p["age"], y["age"])
    res["race_per_group"] = per_group_accuracy(p["race"], y["race"], y["race"], RACES)
    g = per_group_accuracy(p["gender"], y["gender"], y["race"], RACES)
    res["gender_acc_by_race"] = g
    res["gender/worst_group_acc"] = min(g.values())
    res["age_acc_by_race"] = per_group_accuracy(p["age"], y["age"], y["race"], RACES)
    return res


def main():
    model = torchvision.models.resnet34()
    model.fc = torch.nn.Linear(512, 18)
    sd = torch.load(paths.MODELS / "fairface_res34" / "res34_fair_align_multi_7_20190809.pt", map_location="cpu",
                    weights_only=True)
    model.load_state_dict(sd)
    model = model.cuda().eval()

    split = load_split("validation")
    meta = split.meta
    # native 0.25 crops, in the same row order as our processed split
    t = pq.read_table(glob.glob(str(RAW_DIR / "0.25" / "validation-*.parquet"))[0]).to_pandas()
    t["file"] = t["image"].map(lambda d: d["path"])
    t = t.set_index("file").loc[meta["file"]]
    native = np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(d["bytes"], np.uint8), cv2.IMREAD_COLOR),
                                    cv2.COLOR_BGR2RGB) for d in t["image"]])
    o = (split.images.shape[1] - 224) // 2
    ours = np.ascontiguousarray(split.images[:, o : o + 224, o : o + 224])

    outdir = paths.RUNS / "probes"
    outdir.mkdir(parents=True, exist_ok=True)
    for name, imgs in (("native", native), ("ours", ours)):
        p = run(model, imgs)
        cm = np.zeros((7, 7), int)
        np.add.at(cm, (meta["race"].values, p["race"].argmax(1)), 1)
        res = report(p, meta, name)
        (outdir / f"fairface_fairface_res34_{name}.json").write_text(json.dumps(res, indent=2))
        print(f"res34 {name:6s} race={res['race/acc']:.4f} gender={res['gender/acc']:.4f} age={res['age/acc']:.4f} "
              f"(±1: {res['age/off_by_one']:.4f}) race_ece={res['race/ece']:.4f} "
              f"gender_worst={res['gender/worst_group_acc']:.4f}")
        print("race confusion (rows=true, cols=pred), order:", RACES)
        print(cm)
    _ = AGES


if __name__ == "__main__":
    main()
