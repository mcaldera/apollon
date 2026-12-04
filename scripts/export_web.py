"""Make a browser copy of an exported bundle: same model, fp16 weights (half the download), fp32 math.

  APOLLON_WIKIDATA=wikidata_full uv run python scripts/export_web.py [<name>] [--eval-n 500] [--skip-model]

Reads <EXPORTS>/<kind>/<name>/ (scripts/export_model.py) and writes <EXPORTS>/web/<name>/:
  model.fp16w.onnx   every large float32 weight stored as float16, followed by a Cast back to float32. ONNX Runtime
                     folds the casts when the session is created, so the model computes in fp32 exactly like the
                     server model, on WebGPU and on WASM. Only the weights are rounded; dynamic int8 failed on the
                     activations (see export_model.py), which this leaves untouched.
  yunet.onnx         the detector as used in Python (OpenCV)
  yunet.dyn.onnx     the same detector with a dynamic input size, for onnxruntime-web (OpenCV resizes internally,
                     onnxruntime does not)
  bundle.json        the server bundle with models = {"fp16w": ...}, so apollon.runtime can load it
  web_check.json     fp16w vs fp32: probability differences, top-1 agreement and conformal set agreement on real
                     test crops, and accuracy on the Wikidata test split and FairFace validation

The server path (scripts/build_space.py, fp32) does not use any of this.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from apollon import paths
from apollon.release import load_release
from apollon.runtime import RuntimePredictor

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))

PRECISION = "fp16w"
FP16_MAX = 65504.0


def fp16_storage(src, dst, min_elems: int = 1024) -> dict:
    """Store float32 initializers with >= min_elems values as float16 + Cast(to=float). Returns counts."""
    m = onnx.load(str(src))
    g = m.graph
    graph_inputs = {i.name for i in g.input}
    casts, n_conv, n_kept = [], 0, 0
    for init in g.initializer:
        if init.data_type != TensorProto.FLOAT or init.name in graph_inputs:
            continue
        a = numpy_helper.to_array(init)
        if a.size < min_elems or np.abs(a).max() > FP16_MAX:
            n_kept += 1
            continue
        name = init.name
        init.CopyFrom(numpy_helper.from_array(a.astype(np.float16), f"{name}__fp16"))
        casts.append(helper.make_node("Cast", [f"{name}__fp16"], [name], to=TensorProto.FLOAT, name=f"{name}__cast"))
        n_conv += 1
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, str(dst))
    return {"converted": n_conv, "kept_fp32": n_kept}


def dynamic_yunet(src, dst) -> None:
    """YuNet with symbolic H, W (and anchor count), so onnxruntime accepts any input size."""
    m = onnx.load(str(src))
    d = m.graph.input[0].type.tensor_type.shape.dim
    d[2].dim_param, d[3].dim_param = "h", "w"
    for o in m.graph.output:
        o.type.tensor_type.shape.dim[1].dim_param = f"n_{o.name.split('_')[-1]}"
    del m.graph.value_info[:]
    onnx.save(m, str(dst))


def compare(rt_ref: RuntimePredictor, rt: RuntimePredictor, crops: np.ndarray) -> dict:
    p_ref, p = rt_ref.predict_aligned(crops), rt.predict_aligned(crops)
    s_ref, s = rt_ref.sets(p_ref), rt.sets(p)
    r = {"n": len(crops), "max_abs_prob_diff": {}, "top1_agree": {}, "sets_equal": {}}
    for k in p_ref:
        r["max_abs_prob_diff"][k] = float(np.abs(p_ref[k] - p[k]).max())
        r["top1_agree"][k] = float((p_ref[k].argmax(1) == p[k].argmax(1)).mean())
        r["sets_equal"][k] = float((s_ref[k] == s[k]).all(1).mean())
    r["worst_prob_diff"] = max(r["max_abs_prob_diff"].values())
    r["min_top1_agree"] = min(r["top1_agree"].values())
    r["min_sets_equal"] = min(r["sets_equal"].values())
    return r


def main():
    import torch
    from export_model import check_int8, latency, test_images, wiki_test_rows
    from omegaconf import OmegaConf

    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default=None)
    ap.add_argument("--kind", default="teacher", choices=["teacher", "student"])
    ap.add_argument("--eval-n", type=int, default=500, help="images per test set for the accuracy check (0 = skip)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-model", action="store_true", help="reuse model.fp16w.onnx, only rerun the checks")
    args = ap.parse_args()
    name = args.name or load_release().teacher
    src = paths.EXPORTS / args.kind / name
    out = paths.EXPORTS / "web" / name
    out.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((src / "bundle.json").read_text())

    model = out / f"model.{PRECISION}.onnx"
    if not args.skip_model:
        t0 = time.time()
        counts = fp16_storage(src / bundle["models"]["fp32"], model)
        print(f"{model.name}: {model.stat().st_size / 1e6:.0f} MB, {counts} ({time.time() - t0:.0f} s)")
    shutil.copy(src / bundle["detector"]["file"], out / "yunet.onnx")
    dynamic_yunet(src / bundle["detector"]["file"], out / "yunet.dyn.onnx")
    (out / "bundle.json").write_text(json.dumps(bundle | {"models": {PRECISION: model.name}}))

    ck = torch.load(paths.CHECKPOINTS / args.kind / name / "best.pt", map_location="cpu", weights_only=False,
                    mmap=True)  # fmt: skip
    cfg = OmegaConf.create(ck["cfg"])
    del ck
    check: dict = {"source": str(src), "size_mb": {"fp32": round((src / bundle["models"]["fp32"]).stat().st_size / 1e6),
                                                   PRECISION: round(model.stat().st_size / 1e6)}}  # fmt: skip
    wiki, _, rng = test_images(0)
    crops = np.ascontiguousarray(wiki[np.sort(rng.choice(wiki_test_rows(cfg), 64, replace=False))])
    rt32 = RuntimePredictor(src, "fp32", threads=args.threads)
    rtw = RuntimePredictor(out, PRECISION, threads=args.threads)
    check["vs_fp32"] = c = compare(rt32, rtw, crops)
    print(f"{PRECISION} vs fp32 on {c['n']} crops: worst |dp| {c['worst_prob_diff']:.2e}, "
          f"top-1 agree >= {c['min_top1_agree']:.3f}, sets equal >= {c['min_sets_equal']:.3f}")  # fmt: skip
    del rt32
    if args.eval_n:
        r = check_int8(args.kind, name, cfg, rtw, args.eval_n)  # generic: accuracy of any runtime vs the reference
        r = {k: {kk.replace("int8", PRECISION): vv for kk, vv in v.items()} if isinstance(v, dict) else v
             for k, v in r.items()}  # fmt: skip
        check["accuracy"] = r
        print(f"accuracy on {r['n_wiki']} wiki + {r['n_fairface']} FairFace images ({r['secs']} s):")
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"  {k:28s} ref {100 * v['acc_ref']:5.1f}  {PRECISION} {100 * v[f'acc_{PRECISION}']:5.1f}  "
                      f"top-1 agree {100 * v['top1_agree']:5.1f}")  # fmt: skip
    del rtw
    check["latency_cpu"] = latency(out, PRECISION)
    print(f"CPU latency, 2 threads: {check['latency_cpu']}")
    (out / "web_check.json").write_text(json.dumps(check, indent=2))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
