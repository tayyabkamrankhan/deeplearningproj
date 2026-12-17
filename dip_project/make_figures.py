"""Builds the report charts and markdown tables from results/*.json.

    python dip_project/make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
F = os.path.join(R, "figures")
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, GREY, GREEN, RED = "#2a6fdb", "#e8833a", "#9aa0a6", "#2e9d5b", "#d64545"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load(n):
    p = os.path.join(R, n + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def denoise_fig(d):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, noise, title in zip(axs, ("gaussian_s20", "salt_pepper_5"),
                                ("Gaussian noise, sigma = 20", "Salt-and-pepper noise, 5%")):
        rows = [r for r in d if r["noise"] == noise]
        base = [r for r in rows if r["filter"] == "none"][0]["psnr"]
        for f, c in (("gaussian", BLUE), ("median", ORANGE), ("bilateral", GREEN)):
            rr = sorted([r for r in rows if r["filter"] == f], key=lambda r: r["ksize"])
            ax.plot([r["ksize"] for r in rr], [r["psnr"] for r in rr], "o-", color=c, label=f)
        ax.axhline(base, color=GREY, ls="--", label="noisy input")
        ax.set_xlabel("kernel size / bilateral diameter"); ax.set_ylabel("PSNR (dB)"); ax.set_title(title)
        ax.set_xticks([3, 5, 7, 9])
    axs[0].legend(frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(F, "e1_denoise.png"), dpi=150); plt.close()


def seg_fig(s, per):
    names = list(s)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    v = [s[n]["mean_iou"] for n in names]
    cols = [GREY] * (len(names) - 2) + [ORANGE, BLUE]
    axs[0].barh(names[::-1], v[::-1], color=cols[::-1])
    for i, x in enumerate(v[::-1]):
        axs[0].text(x + 0.005, i, f"{x:.3f}", va="center", fontsize=9)
    axs[0].set_xlabel("mean box IoU vs ground truth (500 test images)"); axs[0].set_xlim(0, 0.75)
    bins = np.linspace(0, 1, 21)
    axs[1].hist(per["centre box (50%)"], bins, color=GREY, alpha=0.7, label="centre box baseline")
    axs[1].hist(per["ours: full pipeline"], bins, color=BLUE, alpha=0.7, label="full pipeline")
    axs[1].axvline(0.5, color="k", lw=0.8, ls=":")
    axs[1].set_xlabel("IoU"); axs[1].set_ylabel("images"); axs[1].legend(frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(F, "e3_segmentation.png"), dpi=150); plt.close()


def cls_fig(c):
    res = c["results"]["whole image + pipeline ROI (final)"]
    cm = np.array(res["confusion"]); names = c["names"]
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.colorbar(im, fraction=0.046); plt.tight_layout()
    plt.savefig(os.path.join(F, "e4_confusion.png"), dpi=150); plt.close()


def label_bars(ax, vals, fmt="{:.3f}", fs=6.5):
    for i, v in enumerate(vals):
        ax.text(i, v + 0.008, fmt.format(v), ha="center", fontsize=fs)


def sens_fig(s):
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.8))
    axs = axs.ravel()

    def lbl(p):
        return ", ".join(f"{k}={v}" for k, v in p.items())

    # (a) denoise kernel
    ax = axs[0]; g = s["denoise / ksize"]
    none = [r for r in g if r["params"].get("denoise") == "none"][0]["mean_iou"]
    for f, c in (("gaussian", BLUE), ("median", ORANGE), ("bilateral", GREEN)):
        rr = [r for r in g if r["params"].get("denoise") == f]
        ax.plot([r["params"]["ksize"] for r in rr], [r["mean_iou"] for r in rr], "o-", color=c, label=f)
    ax.axhline(none, color=GREY, ls="--", label="no filter"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("(a) denoising filter and kernel size"); ax.set_xlabel("ksize"); ax.set_ylabel("mean IoU")
    # (b) thresholds
    ax = axs[1]; g = s["threshold"]
    names = []
    for r in g:
        p = r["params"]
        names.append("Otsu" if p == {"threshold": "otsu"} else
                     f"Otsu x{p['otsu_scale']}" if "otsu_scale" in p else
                     f"global {p['global_thresh']}" if p["threshold"] == "global" else f"adaptive b={p['adaptive_block']}")
    cols = [BLUE if n == "Otsu" else ORANGE if n.startswith("Otsu") else GREY if n.startswith("global") else GREEN for n in names]
    ax.bar(range(len(g)), [r["mean_iou"] for r in g], color=cols)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    label_bars(ax, [r["mean_iou"] for r in g], "{:.2f}")
    ax.set_title("(b) threshold selection"); ax.set_ylim(0, 0.7)
    # (c) SE size
    ax = axs[2]; g = s["structuring element"]
    for shp, c in (("ellipse", BLUE), ("rect", ORANGE), ("cross", GREEN)):
        rr = [r for r in g if r["params"]["se_shape"] == shp]
        ax.plot([f"{r['params']['open_size']}/{r['params']['close_size']}" for r in rr],
                [r["mean_iou"] for r in rr], "o-", color=c, label=shp)
    ax.legend(frameon=False, fontsize=8); ax.set_xlabel("opening / closing SE size")
    ax.set_title("(c) structuring element")
    # (d) colour space
    ax = axs[3]; g = s["colour space"]
    nm = [r["params"]["color_space"].upper() + (" + ExG" if r["params"].get("exg_weight") else "") for r in g]
    ax.bar(nm, [r["mean_iou"] for r in g], color=[GREY, GREY, BLUE, ORANGE]); ax.set_ylim(0, 0.7)
    label_bars(ax, [r["mean_iou"] for r in g], fs=8)
    ax.set_title("(d) colour space of the contrast map")
    # (e) enhancement
    ax = axs[4]; g = s["enhancement"]
    nm = []
    for r in g:
        p = r["params"]
        nm.append(p["enhance"] if p["enhance"] != "clahe" else
                  f"CLAHE c={p.get('clahe_clip', 2.0)} t={p.get('clahe_tile', 8)}")
    ax.bar(range(len(g)), [r["mean_iou"] for r in g], color=[BLUE if n == "auto" else GREY for n in nm])
    ax.set_xticks(range(len(g))); ax.set_xticklabels(nm, rotation=45, ha="right", fontsize=7)
    label_bars(ax, [r["mean_iou"] for r in g])
    ax.set_ylim(0, 0.7); ax.set_title("(e) contrast enhancement (clean images)")
    # (f) smoothing / prior
    ax = axs[5]; g = s["score smoothing / centre prior"]
    nm = [lbl(r["params"]).replace("score_blur", "blur").replace("center_prior", "prior") for r in g]
    ax.bar(range(len(g)), [r["mean_iou"] for r in g], color=[BLUE] * 4 + [ORANGE] * 3)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(nm, rotation=45, ha="right", fontsize=7)
    label_bars(ax, [r["mean_iou"] for r in g])
    ax.set_ylim(0, 0.7); ax.set_title("(f) score smoothing and centre prior")
    plt.tight_layout(); plt.savefig(os.path.join(F, "e5_sensitivity.png"), dpi=150); plt.close()


def edge_fig(e):
    keys = ["clean|auto", "low_light|auto", "motion_blur|auto", "gaussian_noise|auto", "occlusion|auto",
            "rotation|auto", "small_scale|auto", "cluttered background (top 25%)", "plain background (bottom 25%)"]
    nm = [k.split("|")[0].replace("_", " ") for k in keys]
    nm[-2], nm[-1] = "cluttered bg", "plain bg"
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(x - 0.2, [e[k]["mean_iou"] for k in keys], 0.4, color=BLUE, label="mean IoU")
    ax.bar(x + 0.2, [e[k]["accuracy"] for k in keys], 0.4, color=ORANGE, label="classification accuracy")
    ax.set_xticks(x); ax.set_xticklabels(nm, rotation=20); ax.legend(frameon=False); ax.set_ylim(0, 0.8)
    ax.axvline(6.5, color=GREY, lw=0.8)
    plt.tight_layout(); plt.savefig(os.path.join(F, "e6_edge_cases.png"), dpi=150); plt.close()


if __name__ == "__main__":
    d = load("e1_denoise"); d and denoise_fig(d)
    s, per = load("e3_segmentation"), load("e3_per_image_iou"); s and seg_fig(s, per)
    c = load("e4_classification"); c and cls_fig(c)
    s5 = load("e5_sensitivity"); s5 and sens_fig(s5)
    e = load("e6_edge_cases"); e and edge_fig(e)
    print("figures written to", F)
