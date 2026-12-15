"""IP102 data preparation (Assignment 02, Section 2).

Steps
1. Read every labelled image listed in IP102's train.txt / val.txt / test.txt.
2. Keep the 82 classes with the most images (the paper's list is unpublished).
3. Re-split stratified 70 % train / 30 % test (seed 42), as in the paper, and hold
   out 10 % of the training part as a validation split for early stopping.
4. Cap every training class at 1,000 images (majority-class reduction).
5. Resize every image once to 224x224 RGB and store it in uint8 .npy memmaps so
   training is not limited by JPEG decoding on Colab's two CPU cores.

Run:  python -m src.data --config configs/baseline_resnet50.yaml --ip102-root /path/to/ip102_v1.1
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .utils import CACHE_DIR, DATA_DIR, FIG_DIR, ensure_dirs, load_config, save_json

SPLITS_CSV = DATA_DIR / "splits.csv"
CLASSES_CSV = DATA_DIR / "classes.csv"
IMG_SIZE = 224


# --------------------------------------------------------------------------- reading
def read_rgb(path, size=IMG_SIZE):
    """Read an image as RGB uint8 resized to size x size. Falls back to PIL for files
    OpenCV cannot decode (IP102 contains a few PNG/GIF files saved with .jpg names)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        try:
            from PIL import Image
            with Image.open(path) as im:
                img = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:
            return np.zeros((size, size, 3), np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if min(img.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def _find_file(root, name):
    hits = [p for p in Path(root).rglob(name)]
    return hits[0] if hits else None


def read_class_names(root):
    """classes.txt lines look like '1 rice leaf roller'. Returns {0: name, ...}."""
    p = _find_file(root, "classes.txt")
    if p is None and Path("classes.txt").exists():
        p = Path("classes.txt")
    names = {}
    if p is not None:
        for line in open(p, encoding="utf-8", errors="ignore"):
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                names[int(parts[0]) - 1] = parts[1].strip()
    return names


def scan_ip102(root):
    """Return a DataFrame (path, orig_label) for all labelled IP102 classification images."""
    root = Path(root)
    lists = {s: _find_file(root, f"{s}.txt") for s in ("train", "val", "test")}
    if lists["train"] is None or lists["test"] is None:
        return scan_class_folders(root)
    # Index all image files once (images may be flat or in per-class folders).
    index = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                index.setdefault(f, os.path.join(dirpath, f))
    rows, missing = [], 0
    for s, p in lists.items():
        if p is None:
            continue
        for line in open(p):
            parts = line.split()
            if len(parts) < 2:
                continue
            name, lab = parts[0], int(parts[1])
            path = index.get(os.path.basename(name))
            if path is None:
                missing += 1
                continue
            rows.append((path, lab, s))
    df = pd.DataFrame(rows, columns=["path", "orig_label", "orig_split"]).drop_duplicates("path")
    print(f"IP102: {len(df)} labelled images, {df.orig_label.nunique()} classes, {missing} listed files missing")
    return df


def scan_class_folders(root):
    """Fallback for copies of IP102 stored as <split>/<class id>/<image> (e.g. some Kaggle
    mirrors). Class ids are taken from the numeric folder names."""
    rows = []
    for dirpath, _, files in os.walk(root):
        name = os.path.basename(dirpath)
        if not name.isdigit():
            continue
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append((os.path.join(dirpath, f), int(name), os.path.basename(os.path.dirname(dirpath))))
    if not rows:
        raise FileNotFoundError(f"No IP102 split files or class folders found under {root}")
    df = pd.DataFrame(rows, columns=["path", "orig_label", "orig_split"]).drop_duplicates("path")
    if df.orig_label.min() == 1 and df.orig_label.max() == 102:
        df["orig_label"] -= 1   # folders numbered 1..102 -> 0-based like train.txt
    print(f"IP102 (class folders): {len(df)} images, {df.orig_label.nunique()} classes")
    return df


# --------------------------------------------------------------------------- splitting
def make_splits(df, cfg):
    d = cfg["data"]
    seed = d["split_seed"]
    counts = df.orig_label.value_counts()
    # Deterministic: most images first, ties broken by class id.
    order = sorted(counts.index, key=lambda c: (-counts[c], c))
    if d.get("class_list"):
        keep = [int(c) for c in d["class_list"]]
    else:
        keep = sorted(order[: d["num_classes"]])
    df = df[df.orig_label.isin(keep)].copy()
    remap = {c: i for i, c in enumerate(keep)}
    df["label"] = df.orig_label.map(remap)

    trainval, test = train_test_split(df, test_size=d["test_frac"], stratify=df.label, random_state=seed)
    train, val = train_test_split(trainval, test_size=d["val_frac"], stratify=trainval.label, random_state=seed)
    train, val, test = train.copy(), val.copy(), test.copy()
    train["split"], val["split"], test["split"] = "train", "val", "test"

    # Majority-class cap on the training split only.
    rng = np.random.default_rng(seed)
    cap = d["max_per_class"]
    keep_idx = []
    for _, g in train.groupby("label").indices.items():
        idx = train.index.values[g]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep_idx.extend(idx.tolist())
    train.loc[~train.index.isin(keep_idx), "split"] = "train_capped_out"
    out = pd.concat([train, val, test]).sort_values(["split", "label", "path"]).reset_index(drop=True)
    return out, keep


def split_stats(splits):
    s = {}
    for name in ("train", "val", "test"):
        part = splits[splits.split == name]
        c = part.label.value_counts()
        s[name] = {"n": int(len(part)), "min_per_class": int(c.min()), "median_per_class": float(c.median()),
                   "max_per_class": int(c.max())}
    s["n_classes"] = int(splits.label.nunique())
    s["n_capped_out"] = int((splits.split == "train_capped_out").sum())
    s["n_total_selected"] = int(len(splits))
    return s


# --------------------------------------------------------------------------- caching
def _load_one(path):
    return read_rgb(path)


def cache_path(split):
    return CACHE_DIR / f"{split}_x.npy", CACHE_DIR / f"{split}_y.npy"


def build_cache(splits, workers=None):
    workers = workers or max(1, os.cpu_count() or 1)
    for split in ("train", "val", "test"):
        xp, yp = cache_path(split)
        part = splits[splits.split == split].reset_index(drop=True)
        done_flag = CACHE_DIR / f"{split}.done"
        if done_flag.exists() and xp.exists():
            print(f"cache {split}: exists ({len(part)} images)")
            continue
        n = len(part)
        x = np.lib.format.open_memmap(xp, mode="w+", dtype=np.uint8, shape=(n, IMG_SIZE, IMG_SIZE, 3))
        with Pool(workers) as pool:
            for i, img in enumerate(pool.imap(_load_one, part.path.tolist(), chunksize=64)):
                x[i] = img
                if (i + 1) % 5000 == 0:
                    print(f"  {split}: {i + 1}/{n}", flush=True)
        x.flush()
        del x
        np.save(yp, part.label.values.astype(np.int64))
        done_flag.touch()
        print(f"cache {split}: {n} images written")


def load_split(split):
    xp, yp = cache_path(split)
    return np.load(xp, mmap_mode="r"), np.load(yp)


def load_synthetic():
    xp, yp = DATA_DIR / "synth_x.npy", DATA_DIR / "synth_y.npy"
    if (DATA_DIR / "synth.done").exists() and xp.exists() and yp.exists():
        return np.load(xp, mmap_mode="r"), np.load(yp)
    return None, None


# --------------------------------------------------------------------------- figures
def fig_samples(splits, class_names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = load_split("train")
    rng = np.random.default_rng(0)
    classes = rng.choice(np.unique(y), 12, replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(14, 5.4))
    for ax, c in zip(axes.flat, classes):
        i = rng.choice(np.where(y == c)[0])
        ax.imshow(x[i])
        ax.set_title(class_names.get(int(c), str(c))[:22], fontsize=8)
        ax.axis("off")
    fig.suptitle("IP102 training samples (224x224, 12 random classes)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline_resnet50.yaml")
    ap.add_argument("--ip102-root", default=os.environ.get("IP102_ROOT", "ip102_v1.1"))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs()

    if SPLITS_CSV.exists():
        splits = pd.read_csv(SPLITS_CSV)
        print(f"using existing {SPLITS_CSV}")
    else:
        df = scan_ip102(args.ip102_root)
        splits, keep = make_splits(df, cfg)
        names = read_class_names(args.ip102_root)
        pd.DataFrame({"label": range(len(keep)), "orig_label": keep,
                      "name": [names.get(c, f"class_{c + 1}") for c in keep],
                      "n_images_ip102": [int((df.orig_label == c).sum()) for c in keep]}
                     ).to_csv(CLASSES_CSV, index=False)
        splits.to_csv(SPLITS_CSV, index=False)

    stats = split_stats(splits)
    save_json(stats, DATA_DIR / "split_stats.json")
    print("split statistics:", stats)
    build_cache(splits, args.workers)
    names = dict(zip(*pd.read_csv(CLASSES_CSV)[["label", "name"]].values.T))
    fig_samples(splits, names, FIG_DIR / "data_samples.png")


if __name__ == "__main__":
    main()
