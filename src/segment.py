"""Pest segmentation (Assignment 02): green-pixel thresholding + GrabCut.

Following the paper, green (vegetation) pixels are marked as probable background,
GrabCut separates the pest, and segments smaller than 500 px^2 are removed. The box
around the largest remaining segment is compared with the IP102 detection ground
truth (VOC boxes) to measure IoU on a sample of the detection subset.

Run:  python -m src.segment --detection-root /path/to/IP102/Detection --n 300
"""
import argparse
import io
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from .data import load_split
from .utils import FIG_DIR, RESULTS_DIR, ensure_dirs, save_json

WORK_SIDE = 320
MIN_AREA = 500


def segment(img_rgb, iters=3):
    """Return (mask uint8 0/1 at original size, box x1,y1,x2,y2)."""
    h0, w0 = img_rgb.shape[:2]
    s = WORK_SIDE / max(h0, w0)
    img = cv2.resize(img_rgb, (max(1, int(w0 * s)), max(1, int(h0 * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    green = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 30)
    mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    mask[green] = cv2.GC_PR_BGD
    b = max(2, int(0.03 * min(h, w)))
    mask[:b, :] = mask[-b:, :] = cv2.GC_BGD
    mask[:, :b] = mask[:, -b:] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        fg = (~green).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]
    if keep:
        big = max(keep, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        fg = np.isin(lab, keep).astype(np.uint8)
        x, y, bw, bh = stats[big, :4]
        box = np.array([x, y, x + bw, y + bh], np.float64) / s
    else:
        box = np.array([0, 0, w0, h0], np.float64)
    fg = cv2.resize(fg, (w0, h0), interpolation=cv2.INTER_NEAREST)
    return fg, box


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def parse_voc(xml_bytes):
    root = ET.fromstring(xml_bytes)
    boxes = []
    for o in root.iter("object"):
        bb = o.find("bndbox")
        if bb is not None:
            boxes.append([float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    return boxes


def _iter_tar(path):
    with tarfile.open(path, "r|*") as tf:
        for m in tf:
            if m.isfile():
                yield m.name, tf.extractfile(m).read()


def load_detection_sample(root, n, time_limit_s=1200):
    """Read n (image, boxes) pairs from IP102 Detection, from folders or streamed tars."""
    root = Path(root)
    t0 = time.time()
    xml_dir = next((p for p in root.rglob("Annotations") if p.is_dir()), None)
    jpg_dir = next((p for p in root.rglob("JPEGImages") if p.is_dir()), None)
    ann = {}
    if xml_dir is not None:
        for p in sorted(xml_dir.glob("*.xml"))[: n * 3]:
            ann[p.stem] = parse_voc(p.read_bytes())
    else:
        tar = next(root.rglob("Annotations*.tar*"), None)
        if tar is None:
            return []
        for name, data in _iter_tar(tar):
            if name.endswith(".xml"):
                ann[Path(name).stem] = parse_voc(data)
                if len(ann) >= n * 3:
                    break
    ann = {k: v for k, v in ann.items() if v}
    wanted = dict(list(ann.items())[: n * 3])
    out = []
    if jpg_dir is not None:
        for k, boxes in wanted.items():
            p = jpg_dir / f"{k}.jpg"
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    out.append((k, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), boxes))
            if len(out) >= n:
                break
    else:
        tar = next(root.rglob("JPEGImages*.tar*"), None)
        if tar is None:
            return []
        for name, data in _iter_tar(tar):
            k = Path(name).stem
            if k in wanted:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    out.append((k, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), wanted[k]))
            if len(out) >= n or time.time() - t0 > time_limit_s:
                break
    return out


def fig_examples(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = load_split("test")
    rng = np.random.default_rng(3)
    idx = rng.choice(len(x), 6, replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    for c, i in enumerate(idx):
        img = np.asarray(x[i])
        m, box = segment(img)
        over = img.copy()
        over[m == 0] = (over[m == 0] * 0.3).astype(np.uint8)
        axes[0, c].imshow(img)
        axes[1, c].imshow(over)
        x1, y1, x2, y2 = box
        axes[1, c].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", lw=1.5))
        axes[0, c].axis("off"); axes[1, c].axis("off")
    axes[0, 0].set_title("input", fontsize=9, loc="left")
    axes[1, 0].set_title("GrabCut segment + box", fontsize=9, loc="left")
    fig.suptitle("Green-threshold + GrabCut pest segmentation")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detection-root", default=None)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    ensure_dirs()
    fig_examples(FIG_DIR / "data_segmentation.png")
    res = {"method": "green threshold + GrabCut, largest segment >= 500 px^2", "n_images": 0}
    if args.detection_root and Path(args.detection_root).exists():
        sample = load_detection_sample(args.detection_root, args.n)
        ious, hits = [], 0
        t0 = time.time()
        for _, img, boxes in sample:
            _, box = segment(img)
            best = max(iou(box, b) for b in boxes)
            ious.append(best)
            hits += best >= 0.5
        if ious:
            res.update({"n_images": len(ious), "mean_iou": float(np.mean(ious)), "median_iou": float(np.median(ious)),
                        "frac_iou_ge_0.5": float(hits / len(ious)), "sec_per_image": (time.time() - t0) / len(ious)})
    else:
        res["note"] = "IP102 Detection data not available; IoU not computed"
    save_json(res, RESULTS_DIR / "segmentation_iou.json")
    print(res)


if __name__ == "__main__":
    main()
