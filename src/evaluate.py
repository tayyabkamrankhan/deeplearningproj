"""Evaluation: clean test metrics (A2, A3) and the IP102-Env benchmark with optional
AdaBN test-time adaptation (A3).

Run:  python -m src.evaluate --runs baseline_resnet50 improved_resnet50 improved_augonly_resnet50 --env --adabn
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from . import corruptions as C
from .data import cache_path
from .models import adapt_batchnorm, build_model
from .train import CachedImages, split_sources, train_sources
from .utils import RESULTS_DIR, RUNS_DIR, ensure_dirs, load_json, save_json


def metrics_from(y, pred, top5_hit=None, num_classes=None):
    labels = np.arange(num_classes) if num_classes else None
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    out = {"accuracy": float((pred == y).mean()), "macro_precision": float(p.mean()),
           "macro_recall": float(r.mean()), "macro_f1": float(f.mean()), "n": int(len(y))}
    if top5_hit is not None:
        out["top5_accuracy"] = float(top5_hit.mean())
    per_class = {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()}
    return out, per_class


@torch.no_grad()
def predict(model, x, device, bs=200):
    """x: uint8 array (N,H,W,3). Returns (pred, top5 indices)."""
    model.eval()
    preds, top5 = [], []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(device).permute(0, 3, 1, 2)
        xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(xb).float()
        preds.append(out.argmax(1).cpu().numpy())
        top5.append(out.topk(5, 1).indices.cpu().numpy())
    return np.concatenate(preds), np.concatenate(top5)


def batches(x, bs=100):
    for i in range(0, len(x), bs):
        yield torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last)


def load_run(name, seed, device):
    d = RUNS_DIR / name / f"seed{seed}"
    cfg = load_json(d / "config.json")
    summ = load_json(d / "train_summary.json")
    model = build_model(cfg, summ["num_classes"])
    model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
    return d, cfg, summ, model.to(device).to(memory_format=torch.channels_last).eval()


def stratified_subset(y, n, seed):
    if n >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        k = max(1, int(round(n * len(ci) / len(y))))
        idx.extend(rng.choice(ci, min(k, len(ci)), replace=False))
    return np.sort(np.array(idx))


# ---- corruption workers --------------------------------------------------------------
_W = {}


def _init(split):
    import cv2
    cv2.setNumThreads(1)
    _W["x"] = np.load(cache_path(split)[0], mmap_mode="r")


def _corrupt_chunk(args):
    idxs, shift, sev, seed = args
    return C.corrupt_batch(_W["x"], idxs, shift, sev, seed)


def corrupted(pool, idx, shift, sev, seed, chunk=250):
    jobs = [(idx[i:i + chunk], shift, sev, seed) for i in range(0, len(idx), chunk)]
    return np.concatenate(pool.map(_corrupt_chunk, jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", action="store_true", help="run the IP102-Env benchmark")
    ap.add_argument("--adabn", action="store_true", help="also evaluate with AdaBN")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xt, yt = np.load(cache_path("test")[0], mmap_mode="r"), np.load(cache_path("test")[1])
    xv, yv = np.load(cache_path("val")[0], mmap_mode="r"), np.load(cache_path("val")[1])
    runs = {}
    for name in args.runs:
        d, cfg, summ, model = load_run(name, args.seed, device)
        runs[name] = (d, cfg, summ, model)
        nc = summ["num_classes"]
        if not (d / "eval" / "metrics.json").exists():
            t0 = time.time()
            pred, top5 = predict(model, xt, device)
            infer_ms = (time.time() - t0) / len(xt) * 1000
            hit5 = (top5 == yt[:, None]).any(1)
            m, per = metrics_from(yt, pred, hit5, nc)
            # Training accuracy: full training set (real + synthetic), eval mode, no augmentation.
            tr = CachedImages(train_sources(), "plain", flip=False)
            tr_correct = 0
            for xs_path, ys in tr.sources:
                xs = np.load(xs_path, mmap_mode="r")
                p_tr, _ = predict(model, xs, device)
                tr_correct += int((p_tr == ys).sum())
            m["train_accuracy"] = tr_correct / len(tr)
            m["inference_ms_per_image"] = infer_ms
            (d / "eval").mkdir(exist_ok=True)
            np.save(d / "eval" / "test_pred.npy", pred)
            np.save(d / "eval" / "test_top5.npy", top5)
            np.save(d / "eval" / "confusion_matrix.npy", confusion_matrix(yt, pred, labels=np.arange(nc)))
            save_json(per, d / "eval" / "per_class.json")
            save_json(m, d / "eval" / "metrics.json")
            print(name, "clean test:", m, flush=True)

    if not args.env:
        return
    ec = next(iter(runs.values()))[1]["eval"]
    seed = ec["env_seed"]
    ti = stratified_subset(yt, ec["env_test_subset"], seed)
    vi = stratified_subset(yv, ec["env_val_subset"], seed + 1)
    yti = yt[ti]
    out_path = RESULTS_DIR / "env_results.json"
    res = load_json(out_path) if out_path.exists() else {"test_subset_n": int(len(ti)), "val_subset_n": int(len(vi)),
                                                          "runs": {}}
    nc = next(iter(runs.values()))[2]["num_classes"]
    spare = {n: build_model(r[1], nc).to(device).to(memory_format=torch.channels_last) for n, r in runs.items()}
    states = {n: {k: v.clone() for k, v in r[3].state_dict().items()} for n, r in runs.items()}

    def eval_condition(xtest, xval):
        out = {}
        for n, (_, _, _, model) in runs.items():
            p, top5 = predict(model, xtest, device)
            m, _ = metrics_from(yti, p, (top5 == yti[:, None]).any(1), nc)
            out[n] = {"acc": m["accuracy"], "f1": m["macro_f1"]}
            if args.adabn:
                sm = spare[n]
                sm.load_state_dict(states[n])
                adapt_batchnorm(sm, batches(xval), device)
                p, _ = predict(sm, xtest, device)
                m, _ = metrics_from(yti, p, None, nc)
                out[n].update({"acc_adabn": m["accuracy"], "f1_adabn": m["macro_f1"]})
        return out

    if "clean" not in res:
        res["clean"] = eval_condition(np.asarray(xt[ti]), np.asarray(xv[vi]))
        save_json(res, out_path)
    with Pool(args.workers, initializer=_init, initargs=("test",)) as pt, \
            Pool(args.workers, initializer=_init, initargs=("val",)) as pv:
        for shift in C.SHIFTS:
            for sev in C.SEVERITIES:
                key = f"{shift}/{sev}"
                if key in res.get("shifts", {}):
                    continue
                t0 = time.time()
                xc = corrupted(pt, ti, shift, sev, seed)
                xvc = corrupted(pv, vi, shift, sev, seed + 7)
                res.setdefault("shifts", {})[key] = eval_condition(xc, xvc)
                save_json(res, out_path)
                accs = {n: round(v["acc"], 4) for n, v in res["shifts"][key].items()}
                print(f"{key}: {accs} ({time.time() - t0:.0f}s)", flush=True)
    print("IP102-Env done ->", out_path)


if __name__ == "__main__":
    main()
