"""
PestSeg-DIP: a classical digital-image-processing pipeline for insect pest
localisation and classification on field images (IP102 detection subset).

CEN 444 Digital Image Processing Lab, Fall 2026, Bahria University Islamabad.

Pipeline stages (each is one function below, in this order):
    1. load_and_resize      -> fixed working resolution
    2. denoise              -> Gaussian / Median / Bilateral filtering
    3. enhance              -> CLAHE on the L channel of CIELAB (or global HE / none)
    4. foreground_map       -> colour-contrast to a background model learnt from the
                               image border, plus Excess-Green vegetation suppression
    5. threshold            -> Otsu / global fixed / adaptive Gaussian
    6. morphology           -> opening, closing, hole filling, component selection
    7. refine_grabcut       -> optional GrabCut refinement seeded by the mask
    8. extract_features     -> colour histogram, LBP texture, HOG, Hu moments, shape
    9. (classifier)         -> RBF-SVM trained in evaluate.py / demo.py

ALL TUNABLE PARAMETERS LIVE IN `CFG` BELOW. To change a kernel size, threshold
method, structuring element or colour space during the demo, edit CFG or pass
--set key=value to demo.py.
"""
from __future__ import annotations

import copy
import time

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

# --------------------------------------------------------------------------
# CONFIGURATION  (live-tuning knobs)
# --------------------------------------------------------------------------
CFG = {
    # stage 1
    "max_side": 400,            # longest image side after resizing (pixels)
    # stage 2: denoising
    "denoise": "bilateral",     # 'none' | 'gaussian' | 'median' | 'bilateral'
    "ksize": 5,                 # Gaussian/Median kernel size (odd); bilateral diameter d
    "bilateral_sigma_color": 50,
    "bilateral_sigma_space": 50,
    # stage 3: contrast enhancement
    "enhance": "auto",          # 'none' | 'he' | 'clahe' | 'auto' (CLAHE only if dark/flat)
    "auto_mean_L": 90,          # 'auto': apply CLAHE if mean L < this ...
    "auto_std_L": 40,           # ... or std of L < this (low contrast)
    "clahe_clip": 2.0,          # CLAHE clip limit
    "clahe_tile": 8,            # CLAHE tile grid (tile x tile)
    # stage 4: foreground map
    "color_space": "lab",       # 'rgb' | 'hsv' | 'lab'  (space used for colour contrast)
    "border_frac": 0.08,        # width of the border strip used as background model
    "bg_clusters": 3,           # k-means clusters in the border background model
    "exg_weight": 0.0,          # weight of the vegetation (Excess-Green) suppression
    "center_prior": 0.6,        # strength of the centre prior (0 = off)
    "score_blur": 15,           # Gaussian smoothing of the score map before thresholding
    # stage 5: thresholding
    "threshold": "otsu",        # 'otsu' | 'global' | 'adaptive'
    "otsu_scale": 1.0,          # multiply Otsu's threshold (<1 = more permissive)
    "global_thresh": 0.35,      # used when threshold == 'global' (score is in [0,1])
    "adaptive_block": 51,       # odd block size for adaptive thresholding
    "adaptive_C": -5,           # constant subtracted in adaptive thresholding
    # stage 6: morphology
    "se_shape": "ellipse",      # 'ellipse' | 'rect' | 'cross'
    "open_size": 5,             # opening structuring element size (removes specks)
    "close_size": 9,            # closing structuring element size (fills gaps)
    "min_area_frac": 0.005,     # components smaller than this fraction are dropped
    "merge_frac": 0.25,         # also keep components with >= this share of the best score mass
    # stage 7: GrabCut refinement
    "grabcut": True,
    "grabcut_iters": 3,
    # stage 8: features
    "feat_size": 96,            # ROI is resized to feat_size x feat_size
    "hog_cell": 16,
    "lbp_radius": 2,
}


def make_cfg(**overrides) -> dict:
    """Return a copy of CFG with some keys overridden."""
    cfg = copy.deepcopy(CFG)
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError(f"unknown config key: {k}")
        cfg[k] = v
    return cfg


# --------------------------------------------------------------------------
# 1. acquisition
# --------------------------------------------------------------------------
def load_and_resize(path_or_img, max_side: int) -> np.ndarray:
    img = cv2.imread(path_or_img) if isinstance(path_or_img, str) else path_or_img
    if img is None:
        raise FileNotFoundError(path_or_img)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


# --------------------------------------------------------------------------
# 2. noise reduction
# --------------------------------------------------------------------------
def denoise(img: np.ndarray, cfg: dict) -> np.ndarray:
    k = int(cfg["ksize"]) | 1                      # force odd
    m = cfg["denoise"]
    if m == "gaussian":
        return cv2.GaussianBlur(img, (k, k), 0)    # sigma derived from k by OpenCV
    if m == "median":
        return cv2.medianBlur(img, k)
    if m == "bilateral":
        return cv2.bilateralFilter(img, k, cfg["bilateral_sigma_color"], cfg["bilateral_sigma_space"])
    return img.copy()


# --------------------------------------------------------------------------
# 3. contrast enhancement
# --------------------------------------------------------------------------
def enhance(img: np.ndarray, cfg: dict) -> np.ndarray:
    m = cfg["enhance"]
    if m == "none":
        return img.copy()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    if m == "auto":
        dark_or_flat = L.mean() < cfg["auto_mean_L"] or L.std() < cfg["auto_std_L"]
        if not dark_or_flat:
            return img.copy()
        m = "clahe"
    if m == "he":
        L = cv2.equalizeHist(L)
    elif m == "clahe":
        t = int(cfg["clahe_tile"])
        L = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(t, t)).apply(L)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------------------
# 4. foreground (pest-likelihood) map
# --------------------------------------------------------------------------
def to_space(img: np.ndarray, space: str) -> np.ndarray:
    """Convert BGR uint8 to a float32 3-channel image with comparable channel ranges."""
    if space == "lab":
        x = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    elif space == "hsv":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        # hue is circular: embed it as (S cos H, S sin H) so red near 0 and 180 stays close
        ang = hsv[..., 0] * (np.pi / 90.0)
        s = hsv[..., 1]
        x = np.dstack([s * np.cos(ang), s * np.sin(ang), hsv[..., 2]])
    else:
        x = img.astype(np.float32)
    return x


def excess_green(img: np.ndarray) -> np.ndarray:
    """ExG = 2g - r - b on chromaticity-normalised channels, scaled to [0,1]."""
    f = img.astype(np.float32) + 1.0
    s = f.sum(axis=2)
    b, g, r = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    exg = 2 * g - r - b                     # in [-1, 2]
    return np.clip(exg, 0, 1)


def foreground_map(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Pest-likelihood score in [0,1].

    Background model: k-means colours of a strip along the image border (field
    photos are framed around the pest, so the border is mostly leaf/soil/sky).
    Score = min distance of each pixel colour to those background colours,
    minus a vegetation term, times a soft centre prior.
    """
    h, w = img.shape[:2]
    x = to_space(img, cfg["color_space"])
    bw = max(2, int(round(cfg["border_frac"] * min(h, w))))
    border = np.concatenate([x[:bw].reshape(-1, 3), x[-bw:].reshape(-1, 3),
                             x[:, :bw].reshape(-1, 3), x[:, -bw:].reshape(-1, 3)])
    k = int(cfg["bg_clusters"])
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(border.astype(np.float32), k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    flat = x.reshape(-1, 3)
    d = np.min(np.linalg.norm(flat[:, None, :] - centers[None, :, :], axis=2), axis=1).reshape(h, w)
    d = d / (np.percentile(d, 99.5) + 1e-6)
    score = np.clip(d, 0, 1)
    if cfg["exg_weight"] > 0:
        score = np.clip(score - cfg["exg_weight"] * excess_green(img), 0, 1)
    if cfg["center_prior"] > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        prior = np.exp(-r2 / 0.8)
        score = score * ((1 - cfg["center_prior"]) + cfg["center_prior"] * prior)
    k = int(cfg["score_blur"])
    if k > 1:
        score = cv2.GaussianBlur(score, (k | 1, k | 1), 0)
    return score.astype(np.float32)


# --------------------------------------------------------------------------
# 5. thresholding
# --------------------------------------------------------------------------
def threshold(score: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    s8 = np.clip(score * 255, 0, 255).astype(np.uint8)
    m = cfg["threshold"]
    if m == "otsu":
        t, _ = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = t * float(cfg["otsu_scale"])
        _, mask = cv2.threshold(s8, int(t), 255, cv2.THRESH_BINARY)
        return mask, t / 255.0
    if m == "adaptive":
        blk = int(cfg["adaptive_block"]) | 1
        mask = cv2.adaptiveThreshold(s8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                     blk, cfg["adaptive_C"])
        # adaptive alone marks texture everywhere; keep only pixels that are also above
        # the global mean of the score
        mask[s8 < s8.mean()] = 0
        return mask, float("nan")
    t = float(cfg["global_thresh"])
    _, mask = cv2.threshold(s8, int(t * 255), 255, cv2.THRESH_BINARY)
    return mask, t


# --------------------------------------------------------------------------
# 6. morphology and component selection
# --------------------------------------------------------------------------
_SE = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}


def structuring_element(shape: str, size: int) -> np.ndarray:
    size = max(1, int(size))
    return cv2.getStructuringElement(_SE[shape], (size, size))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    ff = mask.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 255)       # assumes (0,0) is background
    return mask | cv2.bitwise_not(ff)


def morphology(mask: np.ndarray, score: np.ndarray, cfg: dict) -> np.ndarray:
    if cfg["open_size"] > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, structuring_element(cfg["se_shape"], cfg["open_size"]))
    if cfg["close_size"] > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, structuring_element(cfg["se_shape"], cfg["close_size"]))
    if mask[0, 0] == 0:
        mask = fill_holes(mask)
    # keep the component with the largest total score (area x confidence), plus any
    # other component carrying at least `merge_frac` of that score mass (legs, wings
    # and antennae are often split from the body)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    min_area = cfg["min_area_frac"] * mask.size
    mass = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n)
    mass[0] = -1
    mass[stats[:, cv2.CC_STAT_AREA] < min_area] = -1
    if mass.max() <= 0:                       # everything too small: keep the largest
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return np.where(lab == best, 255, 0).astype(np.uint8)
    keep = mass >= cfg["merge_frac"] * mass.max()
    keep[0] = False
    return np.where(keep[lab], 255, 0).astype(np.uint8)


# --------------------------------------------------------------------------
# 7. GrabCut refinement
# --------------------------------------------------------------------------
def refine_grabcut(img: np.ndarray, mask: np.ndarray, cfg: dict) -> np.ndarray:
    if not cfg["grabcut"] or mask.sum() == 0:
        return mask
    gc = np.full(mask.shape, cv2.GC_BGD, np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    pad = int(0.15 * max(w, h)) + 5
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
    gc[y0:y1, x0:x1] = cv2.GC_PR_BGD
    gc[mask > 0] = cv2.GC_PR_FGD
    core = cv2.erode(mask, structuring_element("ellipse", 7))
    gc[core > 0] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bgd, fgd, int(cfg["grabcut_iters"]), cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out, 8)
    if n > 2:
        out = np.where(lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)
    # GrabCut sometimes collapses; fall back to the morphological mask
    if out.sum() < 0.25 * mask.sum():
        return mask
    return out


# --------------------------------------------------------------------------
# full segmentation
# --------------------------------------------------------------------------
def segment(path_or_img, cfg: dict | None = None, keep_stages: bool = False) -> dict:
    cfg = cfg or CFG
    t0 = time.perf_counter()
    img = load_and_resize(path_or_img, cfg["max_side"])
    den = denoise(img, cfg)
    enh = enhance(den, cfg)
    score = foreground_map(enh, cfg)
    raw, t = threshold(score, cfg)
    morph = morphology(raw, score, cfg)
    final = refine_grabcut(enh, morph, cfg)
    box = cv2.boundingRect(final) if final.any() else (0, 0, img.shape[1], img.shape[0])
    out = {"img": img, "mask": final, "box": box, "thresh": t,
           "seconds": time.perf_counter() - t0}
    if keep_stages:
        out.update(denoised=den, enhanced=enh, score=score, raw_mask=raw, morph_mask=morph)
    return out


# --------------------------------------------------------------------------
# 8. feature extraction
# --------------------------------------------------------------------------
def extract_features(img: np.ndarray, mask: np.ndarray | None, box, cfg: dict | None = None) -> np.ndarray:
    """Feature vector of the pest region.

    colour : HSV histogram (H 18 bins, S 8, V 8) of masked pixels, L1-normalised   -> 34
    texture: uniform LBP histogram (P = 8*radius, R = radius) inside the ROI        -> P+2
    shape  : HOG of the grey ROI (9 orientations, cell `hog_cell`, 2x2 blocks)
    moments: log-scaled Hu moments of the mask                                      -> 7
    geom   : extent, solidity, aspect ratio, eccentricity, relative area            -> 5
    """
    cfg = cfg or CFG
    x, y, w, h = [int(v) for v in box]
    w, h = max(w, 2), max(h, 2)
    roi = img[y:y + h, x:x + w]
    m = np.full(roi.shape[:2], 255, np.uint8) if mask is None else mask[y:y + h, x:x + w]
    if m.sum() == 0:
        m = np.full(roi.shape[:2], 255, np.uint8)
    S = int(cfg["feat_size"])
    roi_r = cv2.resize(roi, (S, S), interpolation=cv2.INTER_AREA)
    m_r = cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST)

    hsv = cv2.cvtColor(roi_r, cv2.COLOR_BGR2HSV)
    hists = [cv2.calcHist([hsv], [c], m_r, [b], [0, r]).ravel()
             for c, b, r in ((0, 18, 180), (1, 8, 256), (2, 8, 256))]
    col = np.concatenate([hh / (hh.sum() + 1e-6) for hh in hists])

    gray = cv2.cvtColor(roi_r, cv2.COLOR_BGR2GRAY)
    R = int(cfg["lbp_radius"]); P = 8 * R
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    lh, _ = np.histogram(lbp[m_r > 0], bins=P + 2, range=(0, P + 2))
    lh = lh / (lh.sum() + 1e-6)

    hg = hog(gray, orientations=9, pixels_per_cell=(cfg["hog_cell"],) * 2,
             cells_per_block=(2, 2), feature_vector=True)

    hu = cv2.HuMoments(cv2.moments(m_r, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    hu = np.clip(hu, -30, 30) / 30.0

    cnts, _ = cv2.findContours(m_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        hull = cv2.contourArea(cv2.convexHull(c)) + 1e-6
        solidity = area / hull
        if len(c) >= 5:
            (_, _), (MA, ma), _ = cv2.fitEllipse(c)
            a, b = max(MA, ma) / 2, min(MA, ma) / 2
            ecc = np.sqrt(1 - (b / (a + 1e-6)) ** 2)
        else:
            ecc = 0.0
    else:
        area, solidity, ecc = 0.0, 0.0, 0.0
    geom = np.array([area / (S * S), solidity, min(w, h) / max(w, h), ecc,
                     (w * h) / (img.shape[0] * img.shape[1])], np.float32)
    return np.concatenate([col, lh, hg, hu, geom]).astype(np.float32)


def pest_descriptor(img: np.ndarray, seg: dict, cfg: dict | None = None) -> np.ndarray:
    """Final descriptor = [whole-image features | segmented-ROI features].

    The whole image carries context (host plant, background) and the ROI carries the
    pest's own colour, texture and shape; combining them classified best (report E4).
    """
    h, w = img.shape[:2]
    return np.concatenate([extract_features(img, None, (0, 0, w, h), cfg),
                           extract_features(img, seg["mask"], seg["box"], cfg)])


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def box_iou(a, b) -> float:
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def box_dice(a, b) -> float:
    i = box_iou(a, b)
    return 2 * i / (1 + i)


def yolo_box(label_line: str, w: int, h: int):
    """YOLO 'cls cx cy bw bh' (normalised) -> (cls, (x, y, w, h)) in pixels."""
    c, cx, cy, bw, bh = label_line.split()[:5]
    cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
    return int(c), (cx - bw / 2, cy - bh / 2, bw, bh)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.PSNR(a, b))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
