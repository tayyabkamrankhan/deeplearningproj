"""Autoencoder-based class balancing (Assignment 02, Section 3.1).

Architecture: six convolutional / six transposed-convolutional layers, 256-d latent
space, MSE loss, Adam (lr 0.001), 50 epochs, batch size 32 (all as in the paper).
It is trained on the training images of the minority classes only (the classes that
need synthetic images), never on validation or test images.

Generation of one synthetic image for class c: encode two real training images of c,
interpolate their latents, add Gaussian latent noise, decode, then refine the decoded
image for `refine_steps` gradient steps so its VGG19 feature maps (conv1_1..conv5_1)
match those of one of the real source images.

Run:  python -m src.autoencoder --config configs/baseline_resnet50.yaml
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .data import load_split
from .utils import CKPT_DIR, DATA_DIR, FIG_DIR, ensure_dirs, load_config, load_json, save_json, seed_everything


def _down(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def _up(i, o, last=False):
    layers = [nn.ConvTranspose2d(i, o, 4, 2, 1)]
    if not last:
        layers += [nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.enc = nn.Sequential(_down(3, 32), _down(32, 64), _down(64, 128), _down(128, 256), _down(256, 256),
                                 nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(inplace=True))      # 224 -> 7
        self.to_z = nn.Linear(256 * 7 * 7, latent_dim)
        self.from_z = nn.Linear(latent_dim, 256 * 7 * 7)
        self.dec = nn.Sequential(nn.ConvTranspose2d(256, 256, 3, 1, 1), nn.ReLU(inplace=True),
                                 _up(256, 256), _up(256, 128), _up(128, 64), _up(64, 32), _up(32, 3, last=True))

    def encode(self, x):
        return self.to_z(self.enc(x).flatten(1))

    def decode(self, z):
        return torch.sigmoid(self.dec(self.from_z(z).view(-1, 256, 7, 7)))

    def forward(self, x):
        return self.decode(self.encode(x))


class VGGFeatures(nn.Module):
    LAYERS = (1, 6, 11, 20, 29)  # relu after conv1_1, conv2_1, conv3_1, conv4_1, conv5_1

    def __init__(self):
        super().__init__()
        self.f = torchvision.models.vgg19(weights="DEFAULT").features[:30].eval()
        for p in self.f.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.f):
            x = layer(x)
            if i in self.LAYERS:
                out.append(x)
        return out


def to_float(xb, device):
    return torch.from_numpy(np.ascontiguousarray(xb)).to(device).permute(0, 3, 1, 2).float() / 255.0


def to_uint8(t):
    return (t.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def train_autoencoder(x, idx, cfg, device):
    """Trained in full precision: the 12,544->256 linear layers overflow float16 under AMP,
    which made the first run diverge to NaN and decode black images."""
    a = cfg["autoencoder"]
    model = ConvAutoencoder(a["latent_dim"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a["lr"])
    rng = np.random.default_rng(0)
    bs, hist = a["batch_size"], []
    t0 = time.time()
    for ep in range(a["epochs"]):
        perm = rng.permutation(idx)
        tot, n = 0.0, 0
        model.train()
        for s in range(0, len(perm), bs):
            b = np.sort(perm[s:s + bs])
            xb = to_float(x[b], device)
            loss = F.mse_loss(model(xb), xb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"autoencoder loss became {loss.item()} at epoch {ep + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        hist.append(tot / n)
        print(f"AE epoch {ep + 1}/{a['epochs']}  mse {hist[-1]:.5f}", flush=True)
    return model, hist, time.time() - t0


def generate(model, vgg, x, y, need, cfg, device, out_x, out_y, progress_path):
    a = cfg["autoencoder"]
    rng = np.random.default_rng(1)
    progress = load_json(progress_path) if progress_path.exists() else {"done": [], "offset": 0}
    offset = progress["offset"]
    model.eval()
    for c, k in need.items():
        if c in progress["done"]:
            continue
        src_idx = np.where(y == c)[0]
        with torch.no_grad():
            zs = torch.cat([model.encode(to_float(x[np.sort(src_idx[i:i + 64])], device))
                            for i in range(0, len(src_idx), 64)])
        # zs rows follow sorted order inside each chunk; src_idx is already sorted.
        z_std = zs.std(0, keepdim=True) if len(zs) > 1 else torch.ones_like(zs[:1])
        made = 0
        while made < k:
            b = min(32, k - made)
            i = rng.integers(0, len(src_idx), b)
            j = rng.integers(0, len(src_idx), b)
            t = torch.from_numpy(rng.uniform(0.2, 0.8, (b, 1))).float().to(device)
            ti, tj = torch.as_tensor(i, device=device), torch.as_tensor(j, device=device)
            z = (1 - t) * zs[ti] + t * zs[tj] + a["latent_noise"] * z_std * torch.randn(b, zs.shape[1], device=device)
            with torch.no_grad():
                img0 = model.decode(z)
            src = to_float(x[src_idx[i]], device)
            img = img0.clone().requires_grad_(True)
            opt = torch.optim.Adam([img], lr=a["refine_lr"])
            with torch.no_grad():
                target = [f.detach() for f in vgg(src)]
            for _ in range(a["refine_steps"]):
                feats = vgg(img)
                loss = sum(F.mse_loss(f, g) for f, g in zip(feats, target))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    img.clamp_(0, 1)
            final = img.detach()
            bad = ~torch.isfinite(final).flatten(1).all(1)
            final[bad] = img0[bad]
            if not torch.isfinite(final).all() or final.mean() < 1e-3:
                raise RuntimeError("synthetic images are blank or not finite; check the autoencoder")
            out_x[offset + made: offset + made + b] = to_uint8(final)
            out_y[offset + made: offset + made + b] = c
            made += b
        offset += k
        out_x.flush()
        np.save(DATA_DIR / "synth_y.npy", out_y)
        progress["done"].append(int(c))
        progress["offset"] = offset
        save_json(progress, progress_path)
        print(f"class {c}: {k} synthetic images", flush=True)


def fig_synthetic(x, y, sx, sy, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    classes = list(dict.fromkeys(sy.tolist()))[:6]
    fig, axes = plt.subplots(len(classes), 6, figsize=(10, 1.8 * len(classes)))
    axes = np.atleast_2d(axes)
    rng = np.random.default_rng(0)
    for r, c in enumerate(classes):
        real = rng.choice(np.where(y == c)[0], 3, replace=False) if (y == c).sum() >= 3 else np.where(y == c)[0][:3]
        syn = rng.choice(np.where(sy == c)[0], 3, replace=False)
        for k in range(6):
            ax = axes[r, k]
            if k < 3 and k < len(real):
                ax.imshow(x[real[k]])
            elif k >= 3:
                ax.imshow(sx[syn[k - 3]])
            ax.axis("off")
            if r == 0:
                ax.set_title("real" if k < 3 else "synthetic", fontsize=8)
    fig.suptitle("Autoencoder class balancing: real vs synthetic training images")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline_resnet50.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs()
    seed_everything(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (DATA_DIR / "synth.done").exists():
        print("synthetic images already generated")
        return

    x, y = load_split("train")
    counts = np.bincount(y, minlength=int(y.max()) + 1)
    target = cfg["data"]["min_per_class"]
    need = {int(c): int(target - n) for c, n in enumerate(counts) if 0 < n < target}
    total = sum(need.values())
    print(f"{len(need)} minority classes need {total} synthetic images")
    minority_idx = np.where(np.isin(y, list(need)))[0]

    ckpt = CKPT_DIR / "autoencoder.pt"
    meta_path = CKPT_DIR / "autoencoder.json"
    model = ConvAutoencoder(cfg["autoencoder"]["latent_dim"]).to(device)
    if ckpt.exists() and np.isfinite(load_json(meta_path).get("final_mse", float("nan"))):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        meta = load_json(meta_path)
    else:
        model, hist, secs = train_autoencoder(x, minority_idx, cfg, device)
        torch.save(model.state_dict(), ckpt)
        meta = {"train_images": int(len(minority_idx)), "epochs": cfg["autoencoder"]["epochs"],
                "final_mse": hist[-1], "mse_history": hist, "train_time_min": round(secs / 60, 2)}
        save_json(meta, meta_path)

    xp = DATA_DIR / "synth_x.npy"
    if xp.exists() and (DATA_DIR / "synth_y.npy").exists():
        sx = np.load(xp, mmap_mode="r+")
        sy = np.load(DATA_DIR / "synth_y.npy")
    else:
        sx = np.lib.format.open_memmap(xp, mode="w+", dtype=np.uint8, shape=(total, 224, 224, 3))
        sy = np.full(total, -1, np.int64)
    vgg = VGGFeatures().to(device)
    t0 = time.time()
    generate(model, vgg, x, y, need, cfg, device, sx, sy, DATA_DIR / "synth_progress.json")
    meta.update({"n_minority_classes": len(need), "n_synthetic": total,
                 "generation_time_min": round((time.time() - t0) / 60, 2),
                 "train_images_before": int(len(y)), "train_images_after": int(len(y) + total)})
    save_json(meta, meta_path)
    (DATA_DIR / "synth.done").touch()
    fig_synthetic(x, y, sx, sy, FIG_DIR / "data_synthetic_ae.png")
    print("done:", meta)


if __name__ == "__main__":
    main()
