"""Environmental data augmentation (EnvAug) for Assignment 03.

Each training image passes, with probability p, through a random chain of one to
`max_ops` environmental operations. The chain output is mixed with the clean image
(AugMix-style) so the pest stays recognisable. All operations work on uint8 RGB
images with OpenCV look-up tables and filters, so they cost about a millisecond each.
"""
import cv2
import numpy as np


def _lut(fn):
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(fn(x) * 255.0, 0, 255).astype(np.uint8)


def op_gamma(img, rng):
    """Low light (gamma > 1, darker) or glare (gamma < 1, brighter)."""
    if rng.random() < 0.5:
        g, gain = rng.uniform(1.3, 2.6), rng.uniform(0.55, 0.95)
    else:
        g, gain = rng.uniform(0.4, 0.8), rng.uniform(1.0, 1.25)
    return cv2.LUT(img, _lut(lambda x: gain * x ** g))


def op_contrast_saturation(img, rng):
    c = rng.uniform(0.35, 1.5)
    mean = img.reshape(-1, 3).mean(0)
    out = np.clip((img.astype(np.float32) - mean) * c + mean, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = cv2.LUT(hsv[..., 1], _lut(lambda x, s=rng.uniform(0.3, 1.6): x * s))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def op_gaussian_blur(img, rng):
    s = rng.uniform(0.6, 3.0)
    return cv2.GaussianBlur(img, (0, 0), s)


def op_gaussian_noise(img, rng):
    sigma = rng.uniform(4, 30)
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _shadow_mask(h, w, rng, coverage):
    mask = np.zeros((h, w), np.uint8)
    n = rng.integers(3, 7)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    r = coverage * max(h, w)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * rng.uniform(0.6, 1.4, n)
    pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    k = int(max(h, w) * rng.uniform(0.05, 0.15)) | 1
    return cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32) / 255.0


def apply_shadow(img, rng, strength, coverage):
    h, w = img.shape[:2]
    m = _shadow_mask(h, w, rng, coverage)[..., None]
    out = img.astype(np.float32) * (1.0 - strength * m)
    return np.clip(out, 0, 255).astype(np.uint8)


def op_shadow(img, rng):
    return apply_shadow(img, rng, rng.uniform(0.3, 0.75), rng.uniform(0.25, 0.6))


def op_vegetation_shift(img, rng):
    """Change the colour of green background pixels (leaf colour / background shift)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    green = ((h >= 30) & (h <= 90) & (s >= 40)).astype(np.float32)
    green = cv2.GaussianBlur(green, (7, 7), 0)[..., None]
    shift = int(rng.integers(-25, 26))
    hsv2 = hsv.copy()
    hsv2[..., 0] = ((h.astype(np.int16) + shift) % 180).astype(np.uint8)
    shifted = cv2.cvtColor(hsv2, cv2.COLOR_HSV2RGB).astype(np.float32)
    field = np.empty_like(shifted)
    field[:] = rng.uniform(40, 200, 3).astype(np.float32)
    a = rng.uniform(0.1, 0.4)
    bg = (1 - a) * shifted + a * field
    out = green * bg + (1 - green) * img.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def op_viewpoint(img, rng):
    """Rotation and scale change (viewpoint and pest size)."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-25, 25), rng.uniform(0.8, 1.2))
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


OPS = [op_gamma, op_contrast_saturation, op_gaussian_blur, op_gaussian_noise,
       op_shadow, op_vegetation_shift, op_viewpoint]


def env_augment(img, rng, p=0.8, max_ops=3):
    """Return an environmentally augmented copy of a uint8 RGB image."""
    if rng.random() >= p:
        return img.copy()
    k = int(rng.integers(1, max_ops + 1))
    out = img
    for i in rng.choice(len(OPS), k, replace=False):
        out = OPS[i](out, rng)
    m = float(rng.beta(1.0, 1.0))
    m = 0.35 + 0.65 * m  # keep at least 35 % of the augmented chain
    return cv2.addWeighted(np.ascontiguousarray(img), 1.0 - m, np.ascontiguousarray(out), m, 0)


def fig_examples(images, path, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    names = ["clean", "gamma", "contrast/sat.", "blur", "noise", "shadow", "vegetation", "viewpoint", "EnvAug chain"]
    fig, axes = plt.subplots(len(images), len(names), figsize=(1.7 * len(names), 1.8 * len(images)))
    axes = np.atleast_2d(axes)
    for r, img in enumerate(images):
        outs = [img] + [op(img, rng) for op in OPS] + [env_augment(img, rng, p=1.0)]
        for c, (o, n) in enumerate(zip(outs, names)):
            axes[r, c].imshow(o)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(n, fontsize=8)
    fig.suptitle("EnvAug operations used in training")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
