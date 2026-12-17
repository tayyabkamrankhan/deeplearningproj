"""
Runs every experiment reported in the project report and writes the result
tables (results/*.json, results/*.md) and figures (results/figures/*.png).

    python dip_project/evaluate.py --data data/ip102_subset            # everything
    python dip_project/evaluate.py --data data/ip102_subset --only seg  # one block

Blocks:
    denoise   E1  PSNR / SSIM / MSE / runtime of Gaussian, Median, Bilateral filters
    enhance   E2  HE vs CLAHE vs gamma on synthetic low-light images
    seg       E3  localisation IoU / Dice / precision-recall vs baselines (500 test images)
    cls       E4  SVM classification: whole image vs pipeline ROI vs ground-truth ROI,
                  feature ablation, confusion matrix; saves the model for demo.py
    sens      E5  parameter sensitivity (kernel, threshold, SE size, colour space, CLAHE)
    edge      E6  edge cases: low light, motion blur, noise, occlusion, rotation, scale, clutter
    stages    stage-by-stage figure and per-stage runtime
All randomness is seeded (seed 0). Parameters were tuned on training images only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FIG = os.path.join(OUT, "figures")
DATA = None
WORKERS = 2


# ------------------------------------------------------------------ helpers
def rows(split=None, every=1):
    r = list(csv.DictReader(open(os.path.join(HERE, "manifest.csv"))))
    if split:
        r = [x for x in r if x["split"] == split]
    return r[::every]


def read(r):
    return cv2.imread(os.path.join(DATA, r["image"]))


def gt_box(r, w, h):
    return P.yolo_box(open(os.path.join(DATA, r["label"])).readline(), w, h)[1]


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f, indent=2)


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def _init(data):                       # makes DATA visible in worker processes on Windows too
    global DATA
    DATA = data
    cv2.setNumThreads(1)


def pmap(fn, items):
    if WORKERS <= 1:
        return [fn(x) for x in items]
    with Pool(WORKERS, initializer=_init, initargs=(DATA,)) as p:
        return p.map(fn, items, chunksize=4)


# ------------------------------------------------------------------ corruptions
def corrupt(img, box, kind, rng):
    """Return (corrupted image, transformed GT box)."""
    h, w = img.shape[:2]
    if kind == "clean":
        return img, box
    if kind == "low_light":          # darken: gamma 2.2 then x0.5 exposure
        lut = (np.clip(((np.arange(256) / 255.0) ** 2.2) * 0.5, 0, 1) * 255).astype(np.uint8)
        return cv2.LUT(img, lut), box
    if kind == "motion_blur":        # 15-px horizontal motion kernel
        k = np.zeros((15, 15), np.float32); k[7, :] = 1 / 15
        return cv2.filter2D(img, -1, k), box
    if kind == "gaussian_noise":     # sigma = 25 grey levels
        n = rng.normal(0, 25, img.shape)
        return np.clip(img + n, 0, 255).astype(np.uint8), box
    if kind == "occlusion":          # grey patch covering ~35% of the pest box
        x, y, bw, bh = [int(v) for v in box]
        pw, ph = int(bw * 0.6), int(bh * 0.6)
        ox = x + rng.integers(0, max(1, bw - pw)); oy = y + rng.integers(0, max(1, bh - ph))
        out = img.copy(); out[oy:oy + ph, ox:ox + pw] = (128, 128, 128)
        return out, box
    if kind == "rotation":           # 30 degrees about the centre
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
        out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        x, y, bw, bh = box
        pts = np.array([[x, y, 1], [x + bw, y, 1], [x, y + bh, 1], [x + bw, y + bh, 1]]) @ M.T
        x0, y0 = np.clip(pts.min(0), 0, [w, h]); x1, y1 = np.clip(pts.max(0), 0, [w, h])
        return out, (x0, y0, x1 - x0, y1 - y0)
    if kind == "small_scale":        # pest 40% of size, image padded back to frame
        s = 0.4
        small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        out = cv2.copyMakeBorder(small, (h - small.shape[0]) // 2, h - small.shape[0] - (h - small.shape[0]) // 2,
                                 (w - small.shape[1]) // 2, w - small.shape[1] - (w - small.shape[1]) // 2,
                                 cv2.BORDER_REPLICATE)
        x, y, bw, bh = box
        dx, dy = (w - small.shape[1]) // 2, (h - small.shape[0]) // 2
        return out, (x * s + dx, y * s + dy, bw * s, bh * s)
    raise ValueError(kind)


# ------------------------------------------------------------------ E1 denoising
def _denoise_one(r):
    img = P.load_and_resize(read(r), P.CFG["max_side"])
    rng = np.random.default_rng(int(r["image"][-10:-4]))
    noisy = {
        "gaussian_s20": np.clip(img + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8),
    }
    sp = img.copy(); m = rng.random(img.shape[:2])
    sp[m < 0.025] = 0; sp[m > 0.975] = 255
    noisy["salt_pepper_5"] = sp
    out = []
    filters = [("none", 0)] + [(f, k) for f in ("gaussian", "median", "bilateral") for k in (3, 5, 7, 9)]
    for nk, nimg in noisy.items():
        for f, k in filters:
            t = time.perf_counter()
            d = P.denoise(nimg, P.make_cfg(denoise=f, ksize=k or 3))
            dt = time.perf_counter() - t
            # edge preservation: correlation of Sobel magnitudes with the clean image
            g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g1 = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY).astype(np.float32)
            e0 = cv2.magnitude(cv2.Sobel(g0, cv2.CV_32F, 1, 0), cv2.Sobel(g0, cv2.CV_32F, 0, 1))
            e1 = cv2.magnitude(cv2.Sobel(g1, cv2.CV_32F, 1, 0), cv2.Sobel(g1, cv2.CV_32F, 0, 1))
            epi = float(np.corrcoef(e0.ravel(), e1.ravel())[0, 1])
            out.append((nk, f, k, P.psnr(img, d), ssim(img, d), P.mse(img, d), epi, dt * 1000))
    return out


def run_denoise():
    res = [x for part in pmap(_denoise_one, rows("test", every=10)) for x in part]
    table = {}
    for nk, f, k, ps, ss, ms, epi, ms_t in res:
        table.setdefault(f"{nk}|{f}|{k}", []).append((ps, ss, ms, epi, ms_t))
    summary = [dict(noise=key.split("|")[0], filter=key.split("|")[1], ksize=int(key.split("|")[2]),
                    psnr=float(np.mean([v[0] for v in vals])), ssim=float(np.mean([v[1] for v in vals])),
                    mse=float(np.mean([v[2] for v in vals])), edge_corr=float(np.mean([v[3] for v in vals])),
                    ms=float(np.mean([v[4] for v in vals])), n=len(vals))
               for key, vals in table.items()]
    save_json("e1_denoise", summary)
    print("E1 done", len(summary))


# ------------------------------------------------------------------ E2 enhancement
def _enh_one(r):
    img = P.load_and_resize(read(r), P.CFG["max_side"])
    dark, _ = corrupt(img, (0, 0, 1, 1), "low_light", None)
    out = []
    lab = cv2.cvtColor(dark, cv2.COLOR_BGR2LAB)
    cands = {"dark (no enhancement)": dark,
             "global HE (L)": P.enhance(dark, P.make_cfg(enhance="he"))}
    for clip in (1.0, 2.0, 3.0, 4.0):
        cands[f"CLAHE clip={clip:g}"] = P.enhance(dark, P.make_cfg(enhance="clahe", clahe_clip=clip))
    inv = (np.clip((np.arange(256) / 255.0) ** (1 / 2.2), 0, 1) * 255).astype(np.uint8)
    cands["gamma 1/2.2"] = cv2.LUT(dark, inv)
    for name, e in cands.items():
        out.append((name, P.psnr(img, e), ssim(img, e), P.mse(img, e),
                    float(cv2.cvtColor(e, cv2.COLOR_BGR2LAB)[..., 0].std())))
    return out


def run_enhance():
    res = [x for part in pmap(_enh_one, rows("test", every=10)) for x in part]
    names = list(dict.fromkeys(r[0] for r in res))
    summary = [dict(method=n, psnr=float(np.mean([r[1] for r in res if r[0] == n])),
                    ssim=float(np.mean([r[2] for r in res if r[0] == n])),
                    mse=float(np.mean([r[3] for r in res if r[0] == n])),
                    L_std=float(np.mean([r[4] for r in res if r[0] == n]))) for n in names]
    save_json("e2_enhance", summary)
    print("E2 done")


# ------------------------------------------------------------------ E3 segmentation
def baseline_box(img, method):
    h, w = img.shape[:2]
    if method == "centre box (50%)":
        return (w * 0.25, h * 0.25, w * 0.5, h * 0.5)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if method == "grey Otsu":
        g = cv2.GaussianBlur(g, (5, 5), 0)
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if m[[0, -1], :].mean() + m[:, [0, -1]].mean() > 255:   # border mostly white: invert
            m = 255 - m
    elif method == "Canny edges + closing":
        e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 50, 150)
        m = cv2.morphologyEx(e, cv2.MORPH_CLOSE, P.structuring_element("ellipse", 15))
    elif method == "ExG green threshold":
        m = np.where(P.excess_green(img) < 0.1, 255, 0).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, P.structuring_element("ellipse", 5))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return (0, 0, w, h)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return tuple(st[i, :4])


SEG_METHODS = ["centre box (50%)", "grey Otsu", "Canny edges + closing", "ExG green threshold",
               "ours: no GrabCut", "ours: full pipeline"]


def _seg_one(r):
    img = P.load_and_resize(read(r), P.CFG["max_side"])
    h, w = img.shape[:2]
    gt = gt_box(r, w, h)
    out = {}
    for m in SEG_METHODS:
        t = time.perf_counter()
        if m.startswith("ours"):
            b = P.segment(img, P.make_cfg(grabcut=(m == "ours: full pipeline")))["box"]
        else:
            b = baseline_box(img, m)
        out[m] = (P.box_iou(b, gt), time.perf_counter() - t)
    return out


def seg_summary(ious, times=None):
    ious = np.asarray(ious)
    d = dict(mean_iou=float(ious.mean()), median_iou=float(np.median(ious)),
             mean_dice=float(np.mean(2 * ious / (1 + ious))),
             **{f"P/R@{t}": float(np.mean(ious >= t)) for t in (0.3, 0.5, 0.7)}, n=int(len(ious)))
    if times is not None:
        d["ms_per_image"] = float(np.mean(times) * 1000)
    return d


def run_seg():
    res = pmap(_seg_one, rows("test"))
    summary = {m: seg_summary([r[m][0] for r in res], [r[m][1] for r in res]) for m in SEG_METHODS}
    save_json("e3_segmentation", summary)
    save_json("e3_per_image_iou", {m: [r[m][0] for r in res] for m in SEG_METHODS})
    print("E3 done", {m: round(v["mean_iou"], 3) for m, v in summary.items()})


# ------------------------------------------------------------------ E4 classification
def _feat_one(r):
    img = P.load_and_resize(read(r), P.CFG["max_side"])
    h, w = img.shape[:2]
    seg = P.segment(img, P.CFG)
    gt = gt_box(r, w, h)
    return (P.extract_features(img, None, (0, 0, w, h)),
            P.extract_features(img, seg["mask"], seg["box"]),
            P.extract_features(img, None, gt))


def feature_slices():
    S = P.CFG["feat_size"]; c = P.CFG["hog_cell"]; R = P.CFG["lbp_radius"]
    nc = S // c; nhog = (nc - 1) ** 2 * 4 * 9
    sizes = [("colour (HSV hist)", 34), ("texture (LBP)", 8 * R + 2), ("shape (HOG)", nhog),
             ("Hu moments", 7), ("geometry", 5)]
    out, s = {}, 0
    for n, k in sizes:
        out[n] = (s, s + k); s += k
    return out


def fit_svm(Xtr, ytr):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    gs = GridSearchCV(pipe, {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.3 / Xtr.shape[1]]},
                      cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=WORKERS)
    gs.fit(Xtr, ytr)
    return gs


def cls_metrics(y, p, labels):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=float(accuracy_score(y, p)), macro_precision=float(pr), macro_recall=float(rc),
                macro_f1=float(f1), confusion=confusion_matrix(y, p, labels=labels).tolist())


def run_cls():
    import joblib
    tr, te = rows("train"), rows("test")
    cache = os.path.join(OUT, "features.npz")
    ytr = np.array([int(r["class_id"]) for r in tr]); yte = np.array([int(r["class_id"]) for r in te])
    if os.path.exists(cache):                       # delete this file to re-extract features
        d = dict(np.load(cache))
    else:
        ftr, fte = pmap(_feat_one, tr), pmap(_feat_one, te)
        d = {f"{s}_{v}": np.stack([f[i] for f in F]) for s, F in (("train", ftr), ("test", fte))
             for i, v in enumerate(("whole", "roi", "gt"))}
        np.savez_compressed(cache, **d, ytr=ytr, yte=yte)
    labels = sorted(set(ytr.tolist()))
    names = {int(r["class_id"]): r["class_name"] for r in tr}
    variants = {
        "whole image only": ("whole",),
        "pipeline ROI only": ("roi",),
        "whole image + pipeline ROI (final)": ("whole", "roi"),
        "ground-truth box ROI only (oracle)": ("gt",),
        "whole image + ground-truth ROI (oracle)": ("whole", "gt"),
    }
    res = {}
    for v, parts in variants.items():
        Xtr = np.hstack([d["train_" + p] for p in parts]); Xte = np.hstack([d["test_" + p] for p in parts])
        gs = fit_svm(Xtr, ytr)
        p = gs.predict(Xte)
        res[v] = dict(cls_metrics(yte, p, labels), best_params=gs.best_params_, cv_acc=float(gs.best_score_))
        if v.endswith("(final)"):
            joblib.dump(dict(model=gs.best_estimator_, labels=labels, names=names),
                        os.path.join(OUT, "svm_final.joblib"), compress=3)
            res[v]["per_class_recall"] = {names[c]: float(np.mean(p[yte == c] == c)) for c in labels}
            res[v]["per_class_precision"] = {names[c]: float(np.mean(yte[p == c] == c)) if (p == c).any() else 0.0
                                             for c in labels}
        print("E4", v, round(res[v]["accuracy"], 3), flush=True)
    # feature-group ablation on the final descriptor (each group taken from both halves)
    Xtr = np.hstack([d["train_whole"], d["train_roi"]]); Xte = np.hstack([d["test_whole"], d["test_roi"]])
    half = d["train_whole"].shape[1]
    abl = {}
    for n, (a, b) in feature_slices().items():
        cols = np.r_[a:b, half + a:half + b]
        gs = fit_svm(Xtr[:, cols], ytr); abl[n + " only"] = float(np.mean(gs.predict(Xte[:, cols]) == yte))
    abl["all features"] = res["whole image + pipeline ROI (final)"]["accuracy"]
    save_json("e4_classification", dict(results=res, ablation=abl, labels=labels,
                                        names=[names[c] for c in labels], n_train=len(tr), n_test=len(te),
                                        feature_dims={k: b - a for k, (a, b) in feature_slices().items()}))
    print("E4 done", abl)


# ------------------------------------------------------------------ E5 sensitivity
SENS = [
    ("denoise / ksize", [dict(denoise="none")] + [dict(denoise=f, ksize=k) for f in ("gaussian", "median", "bilateral")
                                                  for k in (3, 5, 9, 15)]),
    ("threshold", [dict(threshold="otsu")] + [dict(threshold="otsu", otsu_scale=s) for s in (0.6, 0.8, 1.2)]
     + [dict(threshold="global", global_thresh=t) for t in (0.2, 0.3, 0.4, 0.5, 0.6)]
     + [dict(threshold="adaptive", adaptive_block=b) for b in (31, 51, 101)]),
    ("structuring element", [dict(open_size=o, close_size=c, se_shape=s) for s in ("ellipse", "rect", "cross")
                             for o, c in ((1, 1), (3, 5), (5, 9), (9, 15), (15, 25))]),
    ("colour space", [dict(color_space=c) for c in ("rgb", "hsv", "lab")]
     + [dict(color_space="lab", exg_weight=0.5)]),
    ("enhancement", [dict(enhance="none"), dict(enhance="he"), dict(enhance="auto")]
     + [dict(enhance="clahe", clahe_clip=c) for c in (1.0, 2.0, 4.0)]
     + [dict(enhance="clahe", clahe_tile=t) for t in (4, 16)]),
    ("score smoothing / centre prior", [dict(score_blur=b) for b in (1, 7, 15, 31)]
     + [dict(center_prior=c) for c in (0.0, 0.3, 0.9)]),
]


def _sens_one(args):
    r, kws = args
    img = P.load_and_resize(read(r), P.CFG["max_side"])
    h, w = img.shape[:2]; gt = gt_box(r, w, h)
    out = []
    for kw in kws:
        o = P.segment(img, P.make_cfg(grabcut=False, **kw))
        out.append((P.box_iou(o["box"], gt), o["seconds"]))
    return out


def run_sens():
    sub = rows("test", every=2)              # 250 test images, GrabCut off for speed
    allkw = [kw for _, g in SENS for kw in g]
    res = pmap(_sens_one, [(r, allkw) for r in sub])
    arr = np.array(res)                      # images x configs x 2
    out, j = {}, 0
    for name, g in SENS:
        out[name] = []
        for kw in g:
            s = seg_summary(arr[:, j, 0], arr[:, j, 1]); s["params"] = kw; out[name].append(s); j += 1
    save_json("e5_sensitivity", out)
    print("E5 done")


# ------------------------------------------------------------------ E6 edge cases
EDGE = ["clean", "low_light", "motion_blur", "gaussian_noise", "occlusion", "rotation", "small_scale"]


def _edge_one(r):
    import joblib
    mdl = joblib.load(os.path.join(OUT, "svm_final.joblib"))["model"]
    base = P.load_and_resize(read(r), P.CFG["max_side"])
    h, w = base.shape[:2]; gt0 = gt_box(r, w, h)
    rng = np.random.default_rng(int(r["image"][-10:-4]))
    out = {}
    for k in EDGE:
        img, gt = corrupt(base, gt0, k, rng)
        for en in (("auto", "none", "clahe") if k in ("clean", "low_light") else ("auto",)):
            seg = P.segment(img, P.make_cfg(enhance=en))
            f = P.pest_descriptor(seg["img"], seg)
            pred = int(mdl.predict(f[None])[0])
            out[f"{k}|{en}"] = (P.box_iou(seg["box"], gt), pred == int(r["class_id"]))
    # clutter score: colour spread of the border strip (high = cluttered background)
    lab = cv2.cvtColor(base, cv2.COLOR_BGR2LAB).astype(np.float32); bw = 20
    border = np.concatenate([lab[:bw].reshape(-1, 3), lab[-bw:].reshape(-1, 3),
                             lab[:, :bw].reshape(-1, 3), lab[:, -bw:].reshape(-1, 3)])
    out["clutter_score"] = float(border.std(0).mean())
    return out


def run_edge():
    res = pmap(_edge_one, rows("test"))
    keys = [k for k in res[0] if k != "clutter_score"]
    summary = {k: dict(seg_summary([r[k][0] for r in res]), accuracy=float(np.mean([r[k][1] for r in res])))
               for k in keys}
    cs = np.array([r["clutter_score"] for r in res]); q = np.quantile(cs, 0.75)
    for name, sel in (("cluttered background (top 25%)", cs >= q), ("plain background (bottom 25%)", cs <= np.quantile(cs, 0.25))):
        idx = np.where(sel)[0]
        summary[name] = dict(seg_summary([res[i]["clean|auto"][0] for i in idx]),
                             accuracy=float(np.mean([res[i]["clean|auto"][1] for i in idx])))
    save_json("e6_edge_cases", summary)
    print("E6 done", {k: round(v["mean_iou"], 3) for k, v in summary.items()})


# ------------------------------------------------------------------ stage figure + runtime
def run_stages():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    te = rows("test")
    per = json.load(open(os.path.join(OUT, "e3_per_image_iou.json")))["ours: full pipeline"]
    # pick 4 classes' examples with IoU >= 0.6 plus one failure
    picks, seen = [], set()
    for i, r in enumerate(te):
        if per[i] >= 0.65 and r["class_name"] not in seen and len(picks) < 4:
            picks.append(i); seen.add(r["class_name"])
    picks.append(int(np.argmin(per)))
    cols = ["Original", "Denoised + enhanced", "Foreground score", "Otsu mask",
            "Morphology", "GrabCut + box"]
    fig, ax = plt.subplots(len(picks), len(cols), figsize=(14, 2.25 * len(picks)),
                           gridspec_kw=dict(wspace=0.03, hspace=0.08))
    for rr, i in enumerate(picks):
        r = te[i]
        o = P.segment(read(r), P.CFG, keep_stages=True)
        h, w = o["img"].shape[:2]; gt = gt_box(r, w, h)
        final = o["img"].copy()
        ov = final.copy(); ov[o["mask"] > 0] = (0, 0, 255)
        final = cv2.addWeighted(final, 0.6, ov, 0.4, 0)
        x, y, bw, bh = [int(v) for v in gt]; cv2.rectangle(final, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        x, y, bw, bh = o["box"]; cv2.rectangle(final, (x, y), (x + bw, y + bh), (255, 0, 0), 2)
        ims = [o["img"], o["enhanced"], o["score"], o["raw_mask"], o["morph_mask"], final]
        for c, im in enumerate(ims):
            a = ax[rr, c]
            a.imshow(cv2.resize(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (300, 220)),
                     cmap="inferno" if c == 2 else "gray", aspect="auto")
            a.set_xticks([]); a.set_yticks([])
            if rr == 0:
                a.set_title(cols[c], fontsize=10)
        ax[rr, 0].set_ylabel(f"{r['class_name']}\nIoU={P.box_iou(o['box'], gt):.2f}", fontsize=9)
    plt.savefig(os.path.join(FIG, "stages.png"), dpi=130, bbox_inches="tight"); plt.close()

    # per-stage runtime on 100 test images
    stage_t = {k: [] for k in ("resize", "denoise", "enhance", "foreground map", "threshold",
                               "morphology", "GrabCut", "features")}
    cfg = P.CFG
    for r in te[::5]:
        t = time.perf_counter(); img = P.load_and_resize(read(r), cfg["max_side"]); stage_t["resize"].append(time.perf_counter() - t)
        t = time.perf_counter(); d = P.denoise(img, cfg); stage_t["denoise"].append(time.perf_counter() - t)
        t = time.perf_counter(); e = P.enhance(d, cfg); stage_t["enhance"].append(time.perf_counter() - t)
        t = time.perf_counter(); s = P.foreground_map(e, cfg); stage_t["foreground map"].append(time.perf_counter() - t)
        t = time.perf_counter(); m, _ = P.threshold(s, cfg); stage_t["threshold"].append(time.perf_counter() - t)
        t = time.perf_counter(); m = P.morphology(m, s, cfg); stage_t["morphology"].append(time.perf_counter() - t)
        t = time.perf_counter(); g = P.refine_grabcut(e, m, cfg); stage_t["GrabCut"].append(time.perf_counter() - t)
        t = time.perf_counter(); P.extract_features(img, g, cv2.boundingRect(g)); stage_t["features"].append(time.perf_counter() - t)
    save_json("runtime", {k: float(np.mean(v) * 1000) for k, v in stage_t.items()})
    print("stages done")


# ------------------------------------------------------------------ main
BLOCKS = {"denoise": run_denoise, "enhance": run_enhance, "seg": run_seg, "cls": run_cls,
          "sens": run_sens, "edge": run_edge, "stages": run_stages}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ip102_subset")
    ap.add_argument("--only", nargs="*", default=list(BLOCKS))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    DATA, WORKERS = a.data, a.workers
    os.makedirs(FIG, exist_ok=True)
    for b in a.only:
        t = time.time(); BLOCKS[b](); print(f"  [{b}] {time.time() - t:.0f}s", flush=True)
