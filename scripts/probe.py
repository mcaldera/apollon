"""Stage A: linear / MLP probes on frozen embeddings (FairFace: race, gender, age).

uv run python scripts/probe.py --backbones clip_b16 siglip2_b16 ... [--heads linear mlp]

Model selection (weight decay) on a 10% split of FairFace-train; final numbers on FairFace-validation,
which is never used for any choice. Writes runs/probes/fairface_<backbone>_<head>.json and logs to W&B.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from apollon import paths
from apollon.data.fairface import AGES, GENDERS, RACES
from apollon.eval.metrics import classification_report, off_by_one, per_group_accuracy
from apollon.tracking import init_run

TASKS = {"race": len(RACES), "gender": len(GENDERS), "age": len(AGES)}


class Probe(nn.Module):
    def __init__(self, d: int, kind: str, hidden: int = 1024, dropout: float = 0.2):
        super().__init__()
        if kind == "linear":
            self.trunk = nn.Identity()
            h = d
        else:
            self.trunk = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout))
            h = hidden
        self.heads = nn.ModuleDict({t: nn.Linear(h, k) for t, k in TASKS.items()})

    def forward(self, x):
        z = self.trunk(x)
        return {t: h(z) for t, h in self.heads.items()}


def train_probe(xtr, ytr, xva, kind, wd, epochs=40, bs=1024, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = Probe(xtr.shape[1], kind).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    n = len(xtr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device="cuda")
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            out = model(xtr[idx])
            loss = sum(F.cross_entropy(out[t], ytr[t][idx]) for t in TASKS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    with torch.no_grad():
        return model, {t: torch.softmax(v, 1).cpu().numpy() for t, v in model(xva).items()}


def load(backbone, dataset="fairface"):
    from apollon.data.fairface import load_split

    d = paths.EMBEDDINGS / dataset / backbone
    xtr = np.load(d / "train.npy").astype(np.float32)
    xte = np.load(d / "validation.npy").astype(np.float32)
    mtr = load_split("train", paths.PROCESSED / dataset).meta
    mte = load_split("validation", paths.PROCESSED / dataset).meta
    return xtr, mtr, xte, mte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", required=True)
    ap.add_argument("--heads", nargs="+", default=["linear", "mlp"])
    ap.add_argument("--wds", nargs="+", type=float, default=[1e-2, 1e-1, 1.0, 3.0, 10.0])
    ap.add_argument("--dataset", default="fairface", help="fairface (loose crops) | fairface_tight")
    args = ap.parse_args()
    outdir = paths.RUNS / "probes"
    outdir.mkdir(parents=True, exist_ok=True)

    for bb in args.backbones:
        xtr_np, mtr, xte_np, mte = load(bb, args.dataset)
        mu, sd = xtr_np.mean(0), xtr_np.std(0) + 1e-6
        xtr_all = torch.from_numpy((xtr_np - mu) / sd).cuda()
        xte = torch.from_numpy((xte_np - mu) / sd).cuda()
        ytr_all = {t: torch.from_numpy(mtr[t].values).long().cuda() for t in TASKS}
        yte = {t: mte[t].values for t in TASKS}
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(xtr_all))
        nva = len(perm) // 10
        iva, itr = torch.from_numpy(perm[:nva]).cuda(), torch.from_numpy(perm[nva:]).cuda()

        for kind in args.heads:
            # model selection on the held-out part of train (mean accuracy over tasks)
            best = None
            for wd in args.wds:
                _, pv = train_probe(xtr_all[itr], {t: v[itr] for t, v in ytr_all.items()}, xtr_all[iva], kind, wd)
                score = np.mean([(pv[t].argmax(1) == ytr_all[t][iva].cpu().numpy()).mean() for t in TASKS])
                if best is None or score > best[1]:
                    best = (wd, score)
            wd = best[0]
            model, p = train_probe(xtr_all, ytr_all, xte, kind, wd)
            ckdir = paths.CHECKPOINTS / "probes"
            ckdir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "backbone": bb,
                    "kind": kind,
                    "dataset": args.dataset,
                    "state_dict": model.state_dict(),
                    "mu": mu,
                    "sd": sd,
                    "tasks": TASKS,
                },
                ckdir / f"{args.dataset}_{bb}_{kind}.pt",
            )

            res = {"dataset": args.dataset, "backbone": bb, "head": kind, "wd": wd, "dim": int(xtr_all.shape[1])}
            for t in TASKS:
                res.update(classification_report(p[t], yte[t], t))
            res["age/off_by_one"] = off_by_one(p["age"], yte["age"])
            race_g = mte["race"].values
            res["race_per_group"] = per_group_accuracy(p["race"], yte["race"], race_g, RACES)
            g_by_race = per_group_accuracy(p["gender"], yte["gender"], race_g, RACES)
            res["gender_acc_by_race"] = g_by_race
            res["gender/worst_group_acc"] = min(g_by_race.values())
            res["age_acc_by_race"] = per_group_accuracy(p["age"], yte["age"], race_g, RACES)

            (outdir / f"{args.dataset}_{bb}_{kind}.json").write_text(json.dumps(res, indent=2))
            np.savez_compressed(outdir / f"{args.dataset}_{bb}_{kind}_probs.npz", **p)
            run = init_run(
                f"probe-{bb}-{kind}",
                {"backbone": bb, "head": kind, "wd": wd, "dataset": args.dataset},
                group=f"stageA-{args.dataset}",
                job_type="probe",
            )
            run.log({k: v for k, v in res.items() if isinstance(v, float)})
            run.summary.update({k: v for k, v in res.items() if isinstance(v, dict)})
            run.finish()
            print(
                f"{args.dataset:15s} {bb:16s} {kind:6s} wd={wd:<6g} race={res['race/acc']:.4f} "
                f"gender={res['gender/acc']:.4f} "
                f"age={res['age/acc']:.4f} (±1: {res['age/off_by_one']:.4f}) race_ece={res['race/ece']:.4f} "
                f"gender_worst={res['gender/worst_group_acc']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
