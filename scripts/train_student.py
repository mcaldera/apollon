"""Phase 5, step 2: distill the released teacher into a small student. Config: configs/student_*.yaml.

Data, splits, label spaces, geocells and evaluation are the teacher's (taken from its checkpoint), so student and
teacher numbers are directly comparable. Loss per step, on one FairFace + one Wikidata batch:

  kd   : KL(teacher || student) at temperature tau on every head. With kd.all_heads the teacher also supervises
         heads the image has no label for (geo on FairFace faces, race/gender/age on Wikidata faces)
  gt   : the teacher's own supervised losses on the true labels
  feat : 1 - cos(projected student feature, teacher feature)

Teacher outputs come from scripts/teacher_targets.py (teacher_mode: offline; augmentation = mirror + view only)
or from running the teacher on every batch (teacher_mode: online; full augmentation, ~4x slower). Each image is
randomly full or face-only, so the student supports both app views with one set of weights.

APOLLON_WIKIDATA=wikidata_full uv run python scripts/train_student.py configs/student_vit_s16.yaml [k=v ...] [--resume]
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
from apollon.data.wikidata import DATASET as WIKI_DATASET
from apollon.data.wikidata import OUT_DIR as WIKI_DIR
from apollon.models.backbone import BACKBONES, load_backbone
from apollon.models.student import Student
from apollon.release import load_release
from apollon.tracking import init_run
from apollon.train.augment import AugConfig, to_input

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
from probe_geo import cells_name  # noqa: E402
from teacher_targets import DISTILL, load_teacher, teacher_outputs  # noqa: E402
from train_teacher import (  # noqa: E402
    GEO_TASKS,
    MODES,
    Data,
    ema_update,
    evaluate,
    forever,
    max_nonphoto,
    score,
    summary,
)  # fmt: skip


class RowsKD(Dataset):
    """Memmap image rows plus their precomputed teacher logits/features (all 2 flips x 2 views)."""

    def __init__(self, mm: np.memmap, tdir, src: str, n_logits: int, dim: int):
        self.path, self.shape = str(mm.filename), tuple(mm.shape)
        self.rows = np.load(tdir / f"{src}_rows.npy")
        n = len(self.rows)
        self.lp, self.fp = str(tdir / f"{src}_logits.f16"), str(tdir / f"{src}_feats.f16")
        self.lshape, self.fshape = (n, 2, 2, n_logits), (n, 2, 2, dim)
        self.mm = self.lg = self.ft = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=self.shape)
            self.lg = np.memmap(self.lp, dtype=np.float16, mode="r", shape=self.lshape)
            self.ft = np.memmap(self.fp, dtype=np.float16, mode="r", shape=self.fshape)
        j = int(self.rows[i])
        return (torch.from_numpy(np.array(self.mm[j])), j,
                torch.from_numpy(np.array(self.lg[i])), torch.from_numpy(np.array(self.ft[i])))  # fmt: skip


def loaders(cfg, data: Data, tmeta: dict | None, tdir, seed: int):
    """Infinite FairFace / Wikidata iterators. Offline: (img, row, logits, feats); online: (img, row)."""
    from train_teacher import Rows

    g = torch.Generator().manual_seed(seed)
    kw = {"num_workers": cfg.workers, "pin_memory": True, "drop_last": True, "persistent_workers": True,
          "prefetch_factor": 4}
    if tmeta is not None:
        ff = RowsKD(data.ff_train.images, tdir, "ff", tmeta["n_logits"], tmeta["feat_dim"])
        wk = RowsKD(data.wiki, tdir, "wiki", tmeta["n_logits"], tmeta["feat_dim"])
        # targets cover the training split, or a leading part of it (teacher_targets.py --limit, smoke tests)
        assert np.array_equal(ff.rows, data.ff_tr_idx[: len(ff.rows)]), "targets made for another FairFace split"
        assert np.array_equal(wk.rows, data.wiki_split["train"][: len(wk.rows)]), "targets made for another split"
        if len(wk.rows) < len(data.wiki_split["train"]) or len(ff.rows) < len(data.ff_tr_idx):
            print(f"WARNING: partial targets ({len(ff.rows):,} FairFace, {len(wk.rows):,} Wikidata)", flush=True)
    else:
        ff, wk = Rows(data.ff_train.images, data.ff_tr_idx), Rows(data.wiki, data.wiki_split["train"])
    ffl = DataLoader(ff, cfg.batch.fairface, sampler=RandomSampler(ff, generator=g), **kw)
    wks = WeightedRandomSampler(torch.from_numpy(data.wiki_w[: len(wk)]), len(wk), replacement=True, generator=g)
    wkl = DataLoader(wk, cfg.batch.wikidata, sampler=wks, **kw)
    return forever(ffl), forever(wkl)


def to_gpu(bf, bw, i: int) -> torch.Tensor:
    """Field i of the FairFace and Wikidata batches: move each pinned batch, then concatenate on the GPU."""
    return torch.cat([bf[i].cuda(non_blocking=True), bw[i].cuda(non_blocking=True)])


def kd_loss(s: torch.Tensor, t: torch.Tensor, tau: float) -> torch.Tensor:
    """Per-sample KL(softmax(t/tau) || softmax(s/tau)) * tau^2."""
    lt, ls = F.log_softmax(t / tau, 1), F.log_softmax(s / tau, 1)
    return (lt.exp() * (lt - ls)).sum(1) * tau * tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="key=value OmegaConf dotlist")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    tname = cfg.teacher or load_release().teacher
    ckdir, rundir = paths.CHECKPOINTS / "student" / cfg.name, paths.RUNS / "student" / cfg.name
    ckdir.mkdir(parents=True, exist_ok=True)
    rundir.mkdir(parents=True, exist_ok=True)

    # --- the teacher's data setup (labels, splits, cells, FairFace holdout), so numbers are comparable
    tck = torch.load(paths.CHECKPOINTS / "teacher" / tname / "best.pt", map_location="cpu", weights_only=False)
    if tck.get("wiki_dataset", "wikidata") != WIKI_DATASET:
        sys.exit(f"teacher {tname} was trained on '{tck['wiki_dataset']}' but APOLLON_WIKIDATA='{WIKI_DATASET}'")
    tcfg = OmegaConf.create(tck["cfg"])
    dcfg = OmegaConf.create({"seed": tcfg.seed, "data": tcfg.data})
    data = Data(dcfg)
    assert data.sizes == tck["sizes"], f"label space changed since the teacher was trained: {data.sizes}"
    heads = list(tck["sizes"])
    print(f"teacher {tname} | student {cfg.backbone} | fairface train={len(data.ff_tr_idx):,} | "
          f"wikidata train={len(data.wiki_split['train']):,} | heads {data.sizes}", flush=True)  # fmt: skip

    teacher, tmeta, tdir = None, None, DISTILL / (cfg.targets or tname)
    if cfg.teacher_mode == "offline":
        tmeta = json.loads((tdir / "meta.json").read_text())
        if not tmeta.get("complete"):
            sys.exit(f"{tdir} is incomplete: run scripts/teacher_targets.py first")
        assert tmeta["teacher"] == tname and tmeta["heads"] == heads, "targets belong to another teacher"
        tdim = tmeta["feat_dim"]
    else:
        teacher, _, _ = load_teacher(tname)
        teacher.requires_grad_(False)
        tdim = teacher.backbone.dim
    slices = {}
    o = 0
    for h in heads:
        slices[h] = (o, o + tck["sizes"][h])
        o += tck["sizes"][h]
    del tck

    model = Student(load_backbone(cfg.backbone), data.sizes, tdim, cfg.dropout).cuda()
    channels_last = "vit" not in BACKBONES[cfg.backbone].model_id  # ~1.3x faster for CNNs, no gain for ViTs
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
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

    run = init_run(cfg.name, OmegaConf.to_container(cfg) | {"teacher": tname}, group="phase5-student",
                   job_type="train")  # fmt: skip
    aug = AugConfig(**{k: tuple(v) if k == "scale" else v for k, v in cfg.aug.items()})
    w, ls, tau = cfg.loss_weights, cfg.label_smoothing, cfg.kd.tau
    ffit, wkit = loaders(cfg, data, tmeta, tdir, cfg.seed + epoch0)
    meta_ck = {"cfg": OmegaConf.to_container(cfg), "teacher": tname, "sizes": data.sizes,
               "classes": {k: v[0] for k, v in data.geo.lab.items()},
               "cells": str(WIKI_DIR / cells_name(dcfg.data.cells, max_nonphoto(dcfg))),
               "wiki_dataset": WIKI_DATASET, "backbone_license": BACKBONES[cfg.backbone].license}  # fmt: skip

    for epoch in range(epoch0, cfg.epochs):
        model.train()
        t0, seen, acc = time.time(), 0, {}
        for _ in range(steps_per_epoch):
            if step >= total:
                break
            bf, bw = next(ffit), next(wkit)
            xu = to_gpu(bf, bw, 0)
            jf, jw = bf[1].cuda(non_blocking=True), bw[1].cuda(non_blocking=True)
            nf, b = len(bf[0]), len(xu)
            if teacher is None:  # offline: mirror + view only, so the stored teacher outputs stay exact
                flip = torch.rand(b, device="cuda") < aug.p_flip
                view = torch.rand(b, device="cuda") < aug.p_faceonly
                xu = torch.where(flip[:, None, None, None], xu.flip(2), xu)
                x = to_input(xu, data.face, faceonly=view)
                ar, fi, vi = torch.arange(b, device="cuda"), flip.long(), view.long()
                tl, tf = to_gpu(bf, bw, 2)[ar, fi, vi].float(), to_gpu(bf, bw, 3)[ar, fi, vi].float()
            else:  # online: full augmentation, the teacher sees the same augmented image
                x = to_input(xu, data.face, train=True, cfg=aug)
                tl, tf = teacher_outputs(teacher, x, heads)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                out, proj = model.forward_train(x)
            out, proj = {k: v.float() for k, v in out.items()}, proj.float()

            L = {}
            for h in heads:  # distillation
                k = kd_loss(out[h], tl[:, slices[h][0] : slices[h][1]], tau)
                if not cfg.kd.all_heads:
                    k = k[:nf] if h in ("race", "gender", "age") else k[nf:]
                L[f"kd_{h}"] = cfg.kd.weight * w[h] * k.mean()
            if cfg.gt_weight > 0:  # true labels (the teacher's own losses)
                g = cfg.gt_weight
                L["gt_race"] = g * w.race * F.cross_entropy(out["race"][:nf], data.ff_y["race"][jf], label_smoothing=ls)
                L["gt_gender"] = g * w.gender * F.cross_entropy(out["gender"][:nf], data.ff_y["gender"][jf],
                                                                 label_smoothing=ls)  # fmt: skip
                L["gt_age"] = g * w.age * -(data.age_dist[data.ff_y["age"][jf]]
                                            * F.log_softmax(out["age"][:nf], 1)).sum(1).mean()  # fmt: skip
                cell_ll = (data.cell_t[jw] * F.log_softmax(out["geocell"][nf:], 1)).sum(1).mean()
                L["gt_geocell"] = -g * w.geocell * cell_ll
                for t in GEO_TASKS:
                    yt = data.wiki_y[t][jw]
                    if (yt >= 0).any():
                        L[f"gt_{t}"] = g * w[t] * F.cross_entropy(out[t][nf:], yt, ignore_index=-1, label_smoothing=ls)
            if cfg.feat_weight > 0:
                L["feat"] = cfg.feat_weight * (1 - F.cosine_similarity(proj, tf, dim=1)).mean()
            loss = sum(L.values())

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update(ema, model, step, cfg.ema)
            step += 1
            seen += b
            for k, v in L.items():  # summed on the GPU; read back only when logging (no per-step sync)
                acc[k] = acc.get(k, 0.0) + v.detach()
            if step % 50 == 0:
                acc = {k: float(v) for k, v in acc.items()}
                ips = seen / (time.time() - t0)
                log = {f"train/{k}": v / 50 for k, v in acc.items()} | {
                    "train/loss": sum(acc.values()) / 50,
                    "train/lr_scale": sched.get_last_lr()[0] / opt.param_groups[0]["initial_lr"],
                    "train/grad_norm": float(gn), "train/img_per_s": ips,
                    "epoch": epoch + (step % steps_per_epoch) / steps_per_epoch,
                }  # fmt: skip
                run.log(log, step=step)
                kd = sum(v for k, v in acc.items() if k.startswith("kd_")) / 50
                gt = sum(v for k, v in acc.items() if k.startswith("gt_")) / 50
                print(f"ep {epoch} step {step}/{total} loss={log['train/loss']:.3f} kd={kd:.3f} gt={gt:.3f} "
                      f"feat={acc.get('feat', 0) / 50:.3f} | {ips:.0f} img/s", flush=True)  # fmt: skip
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

    # --- final: best EMA checkpoint on the test sets (same files as the teacher's, so the same tools read them)
    st = torch.load(ckdir / "best.pt", map_location="cuda", weights_only=False)
    ema.load_state_dict(st["model"])
    r, probs = evaluate(ema, data, "test", modes=MODES, limit=cfg.eval_limit)
    n_params = sum(p.numel() for n, p in ema.named_parameters() if not n.startswith("proj."))
    r |= {"best_epoch": st["epoch"], "best_step": st["step"], "params_deployed": n_params}
    (rundir / "test.json").write_text(json.dumps(r, indent=2))
    np.savez_compressed(rundir / "test_probs.npz", **{f"{s}/{k}": v for s, p in probs.items() for k, v in p.items()})
    run.summary.update({f"test/{k}": v for k, v in r.items()})
    run.finish()
    print(f"[test] {summary(r)} | {n_params / 1e6:.1f}M params deployed")
    print(pd.Series({k: v for k, v in r.items() if "/acc" in k or "median_km" in k}).round(4).to_string())


if __name__ == "__main__":
    main()
