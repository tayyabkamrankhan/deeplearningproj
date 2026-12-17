"""Classifier training for the baseline (A2) and the improved models (A3).

Baseline:      flip, cross-entropy.
EnvAug only:   flip + EnvAug view, cross-entropy (ablation).
EnvAug + JSD:  clean view + two EnvAug views; CE on the clean view + w * JSD(3 views).

Every run is resumable: `last.pt` is written after each epoch, so a disconnected
Colab session can simply run the same command again.

Run:  python -m src.train --config configs/baseline_resnet50.yaml
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import DATA_DIR, cache_path
from .env_augment import env_augment
from .models import build_model, count_params
from .utils import RUNS_DIR, env_info, ensure_dirs, load_config, load_json, save_json, seed_everything


class CachedImages(Dataset):
    """Reads 224x224 uint8 images from .npy memmaps (opened lazily in each worker)."""

    def __init__(self, sources, mode="plain", flip=True, env_p=0.8, max_ops=3):
        self.sources = sources          # list of (x_path, y_array)
        self.labels = np.concatenate([y for _, y in sources]).astype(np.int64)
        self.offsets = np.cumsum([0] + [len(y) for _, y in sources])
        self.mode, self.flip, self.env_p, self.max_ops = mode, flip, env_p, max_ops
        self._x, self._rng = None, None

    def __len__(self):
        return len(self.labels)

    def _arrays(self):
        if self._x is None:
            import cv2
            cv2.setNumThreads(1)
            self._x = [np.load(p, mmap_mode="r") for p, _ in self.sources]
            info = torch.utils.data.get_worker_info()
            seed = info.seed if info is not None else torch.initial_seed()
            self._rng = np.random.default_rng(seed % (2 ** 32))
        return self._x

    def __getitem__(self, i):
        xs = self._arrays()
        s = int(np.searchsorted(self.offsets, i, side="right") - 1)
        img = np.array(xs[s][i - self.offsets[s]])
        rng = self._rng
        if self.flip and rng.random() < 0.5:
            img = img[:, ::-1]
        img = np.ascontiguousarray(img)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)
        y = int(self.labels[i])
        if self.mode == "plain":
            return t(img), y
        if self.mode == "aug":
            return t(env_augment(img, rng, self.env_p, self.max_ops)), y
        # "jsd": clean view + two independently augmented views
        return (t(img), t(env_augment(img, rng, self.env_p, self.max_ops)),
                t(env_augment(img, rng, self.env_p, self.max_ops)), y)


def train_sources(include_synth=True):
    xp, yp = cache_path("train")
    src = [(xp, np.load(yp))]
    sxp, syp = DATA_DIR / "synth_x.npy", DATA_DIR / "synth_y.npy"
    if include_synth and (DATA_DIR / "synth.done").exists():
        src.append((sxp, np.load(syp)))
    return src


def split_sources(split):
    xp, yp = cache_path(split)
    return [(xp, np.load(yp))]


def jsd_loss(logits_clean, logits_a1, logits_a2):
    p_c, p_1, p_2 = (F.softmax(l.float(), 1) for l in (logits_clean, logits_a1, logits_a2))
    m = torch.clamp((p_c + p_1 + p_2) / 3.0, 1e-7, 1).log()
    return (F.kl_div(m, p_c, reduction="batchmean") + F.kl_div(m, p_1, reduction="batchmean")
            + F.kl_div(m, p_2, reduction="batchmean")) / 3.0


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    tot, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        yb = yb.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(xb)
        tot += F.cross_entropy(out.float(), yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
        n += len(yb)
    return tot / n, correct / n


def run(cfg):
    ensure_dirs()
    tc, imp = cfg["train"], cfg["improvement"]
    out = RUNS_DIR / cfg["name"] / f"seed{tc['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train_summary.json").exists():
        print(f"{out} already finished")
        return out
    seed_everything(tc["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    mode = "plain"
    if imp["env_augment"]:
        mode = "jsd" if imp["jsd_weight"] > 0 else "aug"
    train_ds = CachedImages(train_sources(), mode, True, imp["env_p"], imp["max_ops"])
    val_ds = CachedImages(split_sources("val"), "plain", flip=False)
    num_classes = int(max(train_ds.labels.max(), val_ds.labels.max()) + 1)
    g = torch.Generator()
    g.manual_seed(tc["seed"])
    nw = tc["num_workers"]
    train_dl = DataLoader(train_ds, tc["batch_size"], shuffle=True, num_workers=nw, pin_memory=True,
                          drop_last=True, persistent_workers=nw > 0, generator=g,
                          prefetch_factor=4 if nw > 0 else None)
    val_dl = DataLoader(val_ds, 100, shuffle=False, num_workers=nw, pin_memory=True)

    model = build_model(cfg, num_classes).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam([{"params": model.backbone.parameters(), "lr": tc["lr_backbone"]},
                            {"params": model.head.parameters(), "lr": tc["lr_head"]}],
                           weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=tc["lr_factor"], patience=tc["lr_patience"])
    use_amp = tc["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = {"epoch": 0, "best_val_loss": float("inf"), "best_epoch": 0, "bad_epochs": 0, "history": [],
             "train_time_s": 0.0}
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"resuming {cfg['name']} from epoch {state['epoch']}")
    save_json(cfg, out / "config.json")
    print(f"{cfg['name']}: mode={mode}, train={len(train_ds)}, val={len(val_ds)}, classes={num_classes}, "
          f"params={count_params(model):,}")

    accum = tc["accum_steps"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while state["epoch"] < tc["max_epochs"] and state["bad_epochs"] < tc["patience"]:
        ep = state["epoch"] + 1
        model.train()
        t0 = time.time()
        tot_loss, tot_ce, tot_jsd, correct, n = 0.0, 0.0, 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_dl):
            yb = batch[-1].to(device, non_blocking=True)
            views = [v.to(device, non_blocking=True) for v in batch[:-1]]
            xb = torch.cat(views).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(xb)
            logits = logits.float()
            if mode == "jsd":
                lc, l1, l2 = logits.chunk(3)
                ce = F.cross_entropy(lc, yb)
                js = jsd_loss(lc, l1, l2)
                loss = ce + imp["jsd_weight"] * js
            else:
                lc = logits
                ce = F.cross_entropy(lc, yb)
                js = torch.zeros((), device=device)
                loss = ce
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            b = len(yb)
            tot_loss += loss.item() * b; tot_ce += ce.item() * b; tot_jsd += js.item() * b
            correct += (lc.argmax(1) == yb).sum().item(); n += b
            if step % 200 == 0:
                print(f"  ep {ep} step {step}/{len(train_dl)} loss {loss.item():.3f}", flush=True)
        epoch_time = time.time() - t0
        val_loss, val_acc = evaluate_loader(model, val_dl, device)
        sched.step(val_loss)
        state["train_time_s"] += epoch_time
        rec = {"epoch": ep, "train_loss": tot_loss / n, "train_ce": tot_ce / n, "train_jsd": tot_jsd / n,
               "train_acc": correct / n, "val_loss": val_loss, "val_acc": val_acc, "epoch_time_s": epoch_time,
               "lr_backbone": opt.param_groups[0]["lr"], "lr_head": opt.param_groups[1]["lr"]}
        state["history"].append(rec)
        print(f"epoch {ep}: train_loss {rec['train_loss']:.4f} train_acc {rec['train_acc']:.4f} "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} ({epoch_time:.0f}s)", flush=True)
        # Early stopping and checkpoint selection on validation accuracy: in the first run validation
        # loss rose from epoch 3 (over-confidence) while validation accuracy kept improving.
        score = -val_acc if tc.get("monitor", "val_acc") == "val_acc" else val_loss
        if score < state.get("best_score", float("inf")) - 1e-4:
            state["best_score"], state["best_val_loss"], state["best_epoch"], state["bad_epochs"] = score, val_loss, ep, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            state["bad_epochs"] += 1
        state["epoch"] = ep
        save_json(state["history"], out / "history.json")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, last)

    hist = state["history"]
    best = hist[state["best_epoch"] - 1]
    summary = {
        "name": cfg["name"], "mode": mode, "seed": tc["seed"], "arch": cfg["model"]["arch"],
        "num_classes": num_classes, "n_train": len(train_ds), "n_val": len(val_ds),
        "params": count_params(model), "epochs_run": len(hist), "best_epoch": state["best_epoch"],
        "best_val_loss": state["best_val_loss"], "best_val_acc": best["val_acc"],
        "train_acc_at_best_epoch": best["train_acc"],
        "early_stopped": state["bad_epochs"] >= tc["patience"],
        "mean_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in hist])),
        "total_train_time_min": state["train_time_s"] / 60.0,
        "peak_gpu_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else None,
        "env": env_info(),
    }
    save_json(summary, out / "train_summary.json")
    last.unlink(missing_ok=True)   # keep only best.pt to save Drive space
    print(summary)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if args.max_epochs is not None:
        cfg["train"]["max_epochs"] = args.max_epochs
    run(cfg)


if __name__ == "__main__":
    main()
