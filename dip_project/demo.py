"""
Live demo: run the full pipeline on ANY image (including unseen ones) and show
every stage side by side, the detected box and the predicted pest class.

Examples
    python dip_project/demo.py dip_project/samples/aphids_1.jpg
    python dip_project/demo.py my_photo.jpg --set denoise=median ksize=7
    python dip_project/demo.py my_photo.jpg --set threshold=global global_thresh=0.4
    python dip_project/demo.py my_photo.jpg --set color_space=hsv close_size=15 se_shape=rect
    python dip_project/demo.py my_photo.jpg --set enhance=clahe clahe_clip=4
    python dip_project/demo.py my_photo.jpg --corrupt low_light      # test an edge case
    python dip_project/demo.py dip_project/samples/ --save out/       # a whole folder

--set accepts any key of CFG in pipeline.py. The figure is shown in a window
and also saved to --save (default dip_project/outputs/).
"""
import argparse
import ast
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pipeline as P  # noqa: E402


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass                               # plain string such as median / lab
        out[k] = v
    return out


def load_model():
    path = os.path.join(HERE, "results", "svm_final.joblib")
    if not os.path.exists(path):
        print("(no trained classifier found; run evaluate.py --only cls to create it)")
        return None
    import joblib
    return joblib.load(path)


def run(path, cfg, model, save_dir, show, corrupt=None):
    img = cv2.imread(path)
    if img is None:
        print("cannot read", path); return
    img = P.load_and_resize(img, cfg["max_side"])
    if corrupt:
        from evaluate import corrupt as C
        img, _ = C(img, (0, 0, img.shape[1], img.shape[0]), corrupt, np.random.default_rng(0))
    o = P.segment(img, cfg, keep_stages=True)
    label = ""
    if model is not None:
        f = P.pest_descriptor(o["img"], o, cfg)
        m = model["model"]
        if f.shape[0] != m.n_features_in_:
            # feat_size / hog_cell / lbp_radius changed: the saved SVM expects the default length
            label = (f"feature length {f.shape[0]} != {m.n_features_in_} the classifier was trained on; "
                     "retrain with evaluate.py --only cls (delete results/features.npz first)")
        else:
            c = int(m.predict(f[None])[0])
            label = model["names"][c]
            if hasattr(m, "decision_function"):
                dfun = m.decision_function(f[None])[0]
                top = np.argsort(dfun)[::-1][:3]
                label += "   (top-3: " + ", ".join(model["names"][model["labels"][i]] for i in top) + ")"
    final = o["img"].copy()
    ov = final.copy(); ov[o["mask"] > 0] = (0, 0, 255)
    final = cv2.addWeighted(final, 0.6, ov, 0.4, 0)
    x, y, w, h = o["box"]
    cv2.rectangle(final, (x, y), (x + w, y + h), (255, 0, 0), 2)

    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("1. Original", o["img"]), ("2. Denoised", o["denoised"]),
              ("3. Enhanced", o["enhanced"]), ("4. Foreground score", o["score"]),
              (f"5. Threshold ({cfg['threshold']})", o["raw_mask"]), ("6. Morphology", o["morph_mask"]),
              ("7. GrabCut mask" if cfg["grabcut"] else "7. Final mask", o["mask"]), ("8. Result", final)]
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.5))
    for a, (t, im) in zip(ax.ravel(), panels):
        a.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
                 cmap="inferno" if "score" in t else "gray")
        a.set_title(t, fontsize=11); a.axis("off")
    changed = {k: v for k, v in cfg.items() if P.CFG.get(k) != v}
    fig.suptitle(f"{os.path.basename(path)}  |  predicted: {label or 'n/a'}  |  "
                 f"{o['seconds'] * 1000:.0f} ms" + (f"\nchanged: {changed}" if changed else ""), fontsize=11)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, os.path.splitext(os.path.basename(path))[0] + "_stages.png")
    plt.savefig(out, dpi=110)
    print(f"{os.path.basename(path)}: box={o['box']} class={label or 'n/a'} -> {out}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("--set", nargs="*", help="override config, e.g. ksize=7 threshold=global")
    ap.add_argument("--corrupt", choices=["low_light", "motion_blur", "gaussian_noise", "rotation", "small_scale"])
    ap.add_argument("--save", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--no-show", action="store_true", help="only save the figure")
    a = ap.parse_args()
    cfg = P.make_cfg(**parse_set(a.set))
    model = load_model()
    paths = sorted(glob.glob(os.path.join(a.input, "*.jp*g")) + glob.glob(os.path.join(a.input, "*.png"))) \
        if os.path.isdir(a.input) else [a.input]
    for p in paths:
        run(p, cfg, model, a.save, show=not a.no_show and len(paths) == 1, corrupt=a.corrupt)


if __name__ == "__main__":
    main()
