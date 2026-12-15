"""IP102-Env: deterministic environmental-shift benchmark built from the clean test set.

Eleven shifts x three severities, ImageNet-C style. Every corrupted image is seeded
by (benchmark seed, shift, severity, image index), so all models see identical images.
"Seen" shifts share operation types with EnvAug (at fixed severities); "unseen" shifts
are never used in training.
"""
import cv2
import numpy as np

from .env_augment import _lut, apply_shadow

SEEN = ["low_light", "over_exposure", "low_contrast", "gaussian_blur", "gaussian_noise", "shadow"]
UNSEEN = ["motion_blur", "jpeg", "fog", "color_cast", "low_resolution"]
SHIFTS = SEEN + UNSEEN
SEVERITIES = (1, 2, 3)


def low_light(img, sev, rng):
    g, gain = [(1.6, 0.75), (2.2, 0.6), (3.0, 0.45)][sev - 1]
    return cv2.LUT(img, _lut(lambda x: gain * x ** g))


def over_exposure(img, sev, rng):
    g, gain = [(0.7, 1.15), (0.5, 1.3), (0.35, 1.45)][sev - 1]
    return cv2.LUT(img, _lut(lambda x: gain * x ** g))


def low_contrast(img, sev, rng):
    c = [0.55, 0.35, 0.2][sev - 1]
    mean = img.reshape(-1, 3).mean(0)
    return np.clip((img.astype(np.float32) - mean) * c + mean, 0, 255).astype(np.uint8)


def gaussian_blur(img, sev, rng):
    return cv2.GaussianBlur(img, (0, 0), [1.5, 2.5, 3.5][sev - 1])


def gaussian_noise(img, sev, rng):
    sigma = [12, 22, 35][sev - 1]
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def shadow(img, sev, rng):
    strength, cov = [(0.45, 0.35), (0.6, 0.45), (0.75, 0.55)][sev - 1]
    return apply_shadow(img, rng, strength, cov)


def motion_blur(img, sev, rng):
    length = [9, 15, 21][sev - 1]
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(0, 180), 1.0)
    k = cv2.warpAffine(k, m, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT_101)


def jpeg(img, sev, rng):
    q = [30, 15, 7][sev - 1]
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def fog(img, sev, rng):
    a = [0.3, 0.45, 0.6][sev - 1]
    h, w = img.shape[:2]
    small = rng.uniform(0, 1, (6, 6)).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    field = np.clip(0.6 + 0.4 * field, 0, 1)[..., None] * a
    out = img.astype(np.float32) * (1 - field) + 235.0 * field
    return np.clip(out, 0, 255).astype(np.uint8)


def color_cast(img, sev, rng):
    s = [0.15, 0.28, 0.42][sev - 1]
    warm = rng.random() < 0.5
    gains = np.array([1 + s, 1.0, 1 - s] if warm else [1 - s, 1.0, 1 + s], np.float32)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def low_resolution(img, sev, rng):
    f = [0.4, 0.25, 0.15][sev - 1]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


FUNCS = {f.__name__: f for f in [low_light, over_exposure, low_contrast, gaussian_blur, gaussian_noise, shadow,
                                 motion_blur, jpeg, fog, color_cast, low_resolution]}


def corrupt(img, shift, sev, idx, seed=123):
    rng = np.random.default_rng([seed, SHIFTS.index(shift), sev, int(idx)])
    return FUNCS[shift](np.ascontiguousarray(img), sev, rng)


def corrupt_batch(x, idxs, shift, sev, seed=123):
    return np.stack([corrupt(x[i], shift, sev, i, seed) for i in idxs])


def fig_examples(img, path, idx=0, seed=123):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, len(SHIFTS) + 1, figsize=(1.6 * (len(SHIFTS) + 1), 5.2))
    for r, sev in enumerate(SEVERITIES):
        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(f"severity {sev}", fontsize=8)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("clean", fontsize=8)
        for c, s in enumerate(SHIFTS, 1):
            axes[r, c].imshow(corrupt(img, s, sev, idx, seed))
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(("" if s in SEEN else "*") + s.replace("_", " "), fontsize=7)
    fig.suptitle("IP102-Env shifts (* = unseen in training)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
