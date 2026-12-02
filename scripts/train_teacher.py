"""Stage B: multi-task teacher fine-tune (FairFace attributes + Wikidata geo). Config: configs/teacher_*.yaml.

Every step draws one FairFace batch and one Wikidata batch and runs them through the model together; each
head's loss is computed only on the dataset that labels it. Context masking (face-only crops) is applied
as augmentation. Selection on Wikidata val (face-only by default) and a FairFace-train holdout; final
numbers on Wikidata test (full / face-only / context-only) and FairFace validation.

uv run python scripts/train_teacher.py configs/teacher_clip_l14.yaml [key=value ...] [--resume]
Wikidata version: $APOLLON_WIKIDATA (default "wikidata"); stored in the checkpoint as `wiki_dataset`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from apollon import paths
from apollon.data.fairface import AGES, GENDERS, RACES, load_split
from apollon.data.wikidata import DATASET as WIKI_DATASET
from apollon.data.wikidata import OUT_DIR as WIKI_DIR
from apollon.eval.metrics import ece, off_by_one
from apollon.faces.mask import GRAY, face_ellipse
from apollon.geo.targets import mixture_targets
from apollon.models.backbone import load_backbone
from apollon.models.teacher import Teacher
from apollon.tracking import init_run
from apollon.train.augment import AugConfig, to_input

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
from probe_geo import cells_name  # noqa: E402
from probe_geo import evaluate as geo_evaluate  # noqa: E402
from probe_geo import setup as geo_setup  # noqa: E402

GEO_TASKS = ("continent", "subregion", "country")
MODES = ("full", "faceonly", "context")


class Rows(Dataset):
    """Rows of a uint8 (N, S, S, 3) memmap, opened lazily in each worker, plus their row index."""

    def __init__(self, mm: np.memmap, idx: np.ndarray):
        self.path, self.shape, self.idx = str(mm.filename), tuple(mm.shape), np.asarray(idx)
        self.mm = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=self.shape)
        j = int(self.idx[i])
        return torch.from_numpy(np.array(self.mm[j])), j


def forever(loader):
    while True:
        yield from loader


def fairface_holdout(n: int, seed: int, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """(holdout_idx, train_idx) of FairFace-train. The holdout is not used for model selection (score() is
    Wikidata-only), so it doubles as the FairFace calibration set in Phase 4."""
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(n * frac)
    return np.sort(perm[:n_val]), np.sort(perm[n_val:])


def max_nonphoto(cfg) -> float | None:
    return cfg.data.get("max_nonphoto", None)


class Data:
    """All images, labels and splits, with labels as GPU tensors indexed by memmap row."""

    def __init__(self, cfg):
        dev = "cuda"
        # --- FairFace: train (minus a holdout for selection) / validation (= test)
        ff_tr, self.ff_test = load_split("train"), load_split("validation")
        self.ff_train = ff_tr
        self.ff_val_idx, self.ff_tr_idx = fairface_holdout(len(ff_tr), cfg.seed, cfg.data.fairface_val_frac)
        self.ff_y = {t: torch.from_numpy(ff_tr.meta[t].to_numpy()).long().to(dev) for t in ("race", "gender", "age")}
        k = np.arange(len(AGES))
        a = np.exp(-((k[None] - k[:, None]) ** 2) / (2 * cfg.data.age_sigma**2))
        self.age_dist = torch.from_numpy(a / a.sum(1, keepdims=True)).float().to(dev)

        # --- Wikidata: same labels / geocells / splits as probe_geo.py
        self.geo = geo_setup(cfg.data.min_country, cfg.data.cells, fit_cells=False, max_nonphoto=max_nonphoto(cfg))
        meta = self.geo.meta
        info = json.loads((WIKI_DIR / "images.json").read_text())
        self.wiki = np.memmap(WIKI_DIR / "images.u8", dtype=np.uint8, mode="r", shape=tuple(info["shape"]))
        self.wiki_y = {t: torch.from_numpy(self.geo.y[t]).long().to(dev) for t in GEO_TASKS}
        if cfg.data.ancestry_mixture:
            comps = {
                "self": (meta.lat.to_numpy(), meta.lon.to_numpy()),
                "father": (meta.father_lat.to_numpy(float), meta.father_lon.to_numpy(float)),
                "mother": (meta.mother_lat.to_numpy(float), meta.mother_lon.to_numpy(float)),
            }
            cell_t = mixture_targets(self.geo.cells, comps)
        else:
            cell_t = self.geo.cell_t
        self.cell_t = torch.from_numpy(cell_t).to(dev)
        self.wiki_split = {s: np.where(meta.split.to_numpy() == s)[0] for s in ("train", "val", "calib", "test")}
        tr = self.wiki_split["train"]
        if cfg.data.wiki_balance == "sqrt":
            c = meta.birth_iso3.iloc[tr].fillna("?")
            n_c = c.map(c.value_counts()).to_numpy(float)
            self.wiki_w = 1.0 / np.sqrt(n_c)
        else:
            self.wiki_w = np.ones(len(tr))
        self.face = torch.from_numpy(face_ellipse(info["preset"])).to(dev)
        self.sizes = {"race": len(RACES), "gender": len(GENDERS), "age": len(AGES)} | self.geo.sizes

    def loaders(self, cfg, seed: int):
        g = torch.Generator().manual_seed(seed)
        ff = Rows(self.ff_train.images, self.ff_tr_idx)
        wk = Rows(self.wiki, self.wiki_split["train"])
        kw = {"num_workers": cfg.workers, "pin_memory": True, "drop_last": True, "persistent_workers": True}
        ffl = DataLoader(ff, cfg.batch.fairface, sampler=RandomSampler(ff, generator=g), **kw)
        wks = WeightedRandomSampler(torch.from_numpy(self.wiki_w), len(wk), replacement=True, generator=g)
        wkl = DataLoader(wk, cfg.batch.wikidata, sampler=wks, **kw)
        return forever(ffl), forever(wkl)


@torch.no_grad()
def predict(model, mm: np.memmap, idx: np.ndarray, face: torch.Tensor, mode: str, bs: int = 256) -> dict:
    model.eval()
    out: dict[str, list] = {}
    for i in range(0, len(idx), bs):
        xb = torch.from_numpy(np.ascontiguousarray(mm[idx[i : i + bs]])).cuda(non_blocking=True)
        if mode == "context":
            xb[:, face] = GRAY
        x = to_input(xb, face, train=False, faceonly=mode == "faceonly")
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x)
        for k, v in o.items():
            out.setdefault(k, []).append(torch.softmax(v.float(), 1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def balanced_acc(p: np.ndarray, y: np.ndarray) -> float:
    m = y >= 0
    pred, y = p[m].argmax(1), y[m]
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def evaluate(model, data: Data, split: str, modes=("full", "faceonly"), limit=None) -> tuple[dict, dict]:
    """split: 'val' (Wikidata val + FairFace-train holdout) or 'test' (Wikidata test + FairFace validation)."""
    r, probs = {}, {}
    idx = data.wiki_split[split][:limit]
    y = {t: data.geo.y[t][idx] for t in GEO_TASKS}
    for mode in modes:
        p = predict(model, data.wiki, idx, data.face, mode)
        probs[f"wiki_{mode}"] = p
        r |= {f"wiki_{mode}/{k}": v for k, v in geo_evaluate(p, y, data.geo.cells, data.geo.meta.iloc[idx]).items()}
        r[f"wiki_{mode}/country/balanced_acc"] = balanced_acc(p["country"], y["country"])
    if split == "val":
        mm, fidx, fmeta = data.ff_train.images, data.ff_val_idx, data.ff_train.meta.iloc[data.ff_val_idx]
    else:
        mm, fidx, fmeta = data.ff_test.images, np.arange(len(data.ff_test)), data.ff_test.meta
    fidx, fmeta = fidx[:limit], fmeta.iloc[:limit]
    p = predict(model, mm, fidx, data.face, "full")
    probs["fairface"] = {k: p[k] for k in ("race", "gender", "age")}
    for t in ("race", "gender", "age"):
        yt = fmeta[t].to_numpy()
        r[f"ff/{t}/acc"] = float((p[t].argmax(1) == yt).mean())
        r[f"ff/{t}/ece"] = ece(p[t], yt)
    r["ff/age/off_by_one"] = off_by_one(p["age"], fmeta.age.to_numpy())
    return r, probs


def score(r: dict, select_on: str) -> float:
    return r[f"wiki_{select_on}/country/acc"] + r[f"wiki_{select_on}/geo/acc@750km"]


@torch.no_grad()
def ema_update(ema, model, step: int, decay: float):
    d = min(decay, (1 + step) / (10 + step))
    ep, mp = list(ema.parameters()), list(model.parameters())
    torch._foreach_lerp_(ep, mp, 1 - d)
    for eb, mb in zip(ema.buffers(), model.buffers(), strict=True):  # BatchNorm running stats (CNN students)
        eb.copy_(mb)


def summary(r: dict) -> str:
    keys = [("wiki_full/country/acc", "cty"), ("wiki_faceonly/country/acc", "cty_face"),
            ("wiki_faceonly/geo/median_km", "km_face"), ("ff/race/acc", "race"), ("ff/gender/acc", "gender"),
            ("ff/age/acc", "age")]  # fmt: skip
    return " ".join(f"{n}={r[k]:.3f}" if "km" not in k else f"{n}={r[k]:.0f}" for k, n in keys if k in r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="key=value OmegaConf dotlist")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    ckdir = paths.CHECKPOINTS / "teacher" / cfg.name
    rundir = paths.RUNS / "teacher" / cfg.name
    ckdir.mkdir(parents=True, exist_ok=True)
    rundir.mkdir(parents=True, exist_ok=True)

    data = Data(cfg)
    print(
        f"fairface train={len(data.ff_tr_idx):,} holdout={len(data.ff_val_idx):,} test={len(data.ff_test):,} | "
        f"wikidata " + " ".join(f"{s}={len(v):,}" for s, v in data.wiki_split.items()) + f" | heads {data.sizes}",
        flush=True,
    )

    model = Teacher(load_backbone(cfg.backbone), data.sizes, cfg.dropout).cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if cfg.grad_checkpointing:
        model.set_grad_checkpointing(True)
    opt = torch.optim.AdamW(model.param_groups(cfg.optim.lr, cfg.optim.head_lr, cfg.optim.layer_decay, cfg.optim.wd))
    steps_per_epoch = len(data.wiki_split["train"]) // cfg.batch.wikidata
    total = cfg.max_steps or cfg.epochs * steps_per_epoch
    warm = min(cfg.optim.warmup_steps, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )
    scaler = torch.amp.GradScaler("cuda")
    step, epoch0, best = 0, 0, -1.0
    if args.resume and (ckdir / "last.pt").exists():
        st = torch.load(ckdir / "last.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        step, epoch0, best = st["step"], st["epoch"] + 1, st["best"]
        print(f"resumed at epoch {epoch0} step {step} (best {best:.4f})", flush=True)

    run = init_run(cfg.name, OmegaConf.to_container(cfg), group="stageB-teacher", job_type="train")
    aug = AugConfig(**{k: tuple(v) if k == "scale" else v for k, v in cfg.aug.items()})
    w, ls = cfg.loss_weights, cfg.label_smoothing
    ffit, wkit = data.loaders(cfg, cfg.seed + epoch0)
    meta_ck = {"cfg": OmegaConf.to_container(cfg), "sizes": data.sizes,
               "classes": {k: v[0] for k, v in data.geo.lab.items()},
               "cells": str(WIKI_DIR / cells_name(cfg.data.cells, max_nonphoto(cfg))),
               "wiki_dataset": WIKI_DATASET}  # fmt: skip

    for epoch in range(epoch0, cfg.epochs):
        model.train()
        t0, seen, acc = time.time(), 0, {}
        for _ in range(steps_per_epoch):
            if step >= total:
                break
            (xf, jf), (xw, jw) = next(ffit), next(wkit)
            xf, xw = xf.cuda(non_blocking=True), xw.cuda(non_blocking=True)
            jf, jw = jf.cuda(non_blocking=True), jw.cuda(non_blocking=True)
            nf = len(xf)
            x = to_input(torch.cat([xf, xw]), data.face, train=True, cfg=aug)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            out = {k: v.float() for k, v in out.items()}
            L = {
                "race": F.cross_entropy(out["race"][:nf], data.ff_y["race"][jf], label_smoothing=ls),
                "gender": F.cross_entropy(out["gender"][:nf], data.ff_y["gender"][jf], label_smoothing=ls),
                "age": -(data.age_dist[data.ff_y["age"][jf]] * F.log_softmax(out["age"][:nf], 1)).sum(1).mean(),
                "geocell": -(data.cell_t[jw] * F.log_softmax(out["geocell"][nf:], 1)).sum(1).mean(),
            }
            for t in GEO_TASKS:
                yt = data.wiki_y[t][jw]
                if (yt >= 0).any():
                    L[t] = F.cross_entropy(out[t][nf:], yt, ignore_index=-1, label_smoothing=ls)
            loss = sum(w[k] * v for k, v in L.items())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update(ema, model, step, cfg.ema)
            step += 1
            seen += len(x)
            for k, v in L.items():
                acc[k] = acc.get(k, 0.0) + v.item()
            if step % 50 == 0:
                n = 50
                ips = seen / (time.time() - t0)
                log = {f"train/{k}": v / n for k, v in acc.items()} | {
                    "train/loss": sum(w[k] * v / n for k, v in acc.items()),
                    "train/lr_scale": sched.get_last_lr()[0] / opt.param_groups[0]["initial_lr"],
                    "train/grad_norm": float(gn),
                    "train/img_per_s": ips,
                    "epoch": epoch + (step % steps_per_epoch) / steps_per_epoch,
                }
                run.log(log, step=step)
                print(
                    f"ep {epoch} step {step}/{total} loss={log['train/loss']:.3f} "
                    + " ".join(f"{k}={v / n:.3f}" for k, v in acc.items())
                    + f" | {ips:.0f} img/s",
                    flush=True,
                )
                acc = {}

        r, _ = evaluate(ema, data, "val", limit=cfg.eval_limit)
        s = score(r, cfg.select_on)
        run.log({f"val/{k}": v for k, v in r.items()} | {"val/score": s}, step=step)
        print(f"[val ep {epoch}] score={s:.4f} {summary(r)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if s > best:
            best = s
            torch.save({"model": ema.state_dict(), "step": step, "epoch": epoch, "val": r} | meta_ck, ckdir / "best.pt")
        torch.save(
            {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
             "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step, "epoch": epoch, "best": best},
            ckdir / "last.pt",
        )  # fmt: skip
        if step >= total:
            break

    # --- final: best EMA checkpoint on the test sets
    st = torch.load(ckdir / "best.pt", map_location="cuda", weights_only=False)
    ema.load_state_dict(st["model"])
    r, probs = evaluate(ema, data, "test", modes=MODES, limit=cfg.eval_limit)
    r |= {"best_epoch": st["epoch"], "best_step": st["step"]}
    (rundir / "test.json").write_text(json.dumps(r, indent=2))
    np.savez_compressed(rundir / "test_probs.npz", **{f"{s}/{k}": v for s, p in probs.items() for k, v in p.items()})
    run.summary.update({f"test/{k}": v for k, v in r.items()})
    run.finish()
    print(f"[test] {summary(r)}")
    print(pd.Series({k: v for k, v in r.items() if "/acc" in k or "median_km" in k}).round(4).to_string())


if __name__ == "__main__":
    main()
