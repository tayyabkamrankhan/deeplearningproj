"""Build the result tables and figures for the Assignment 02 and 03 reports.

Writes results/a2_paper_vs_reproduced.md, results/a3_comparison.md, results/summary.json
and every figure named in the reports into figures/.

Run:  python -m src.report --baseline baseline_resnet50 --improved improved_resnet50 --augonly improved_augonly_resnet50
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import corruptions as C
from .data import CLASSES_CSV, cache_path, load_synthetic
from .env_augment import fig_examples as env_fig
from .utils import CKPT_DIR, DATA_DIR, FIG_DIR, RESULTS_DIR, RUNS_DIR, ensure_dirs, load_json, save_json

PAPER = {"test_accuracy": 84.95, "precision": 80.10, "recall": 79.30, "train_accuracy": 91.91, "iou": 80.0}
COL = {"baseline": "#5B6770", "augonly": "#E39B3B", "improved": "#2B7BB9"}
LABEL = {"baseline": "Baseline", "augonly": "EnvAug", "improved": "EnvAug+JSD"}


def pct(v):
    return None if v is None else 100.0 * v


def f2(v):
    return "–" if v is None else f"{v:.2f}"


def load_run(name, seed):
    d = RUNS_DIR / name / f"seed{seed}"
    if not (d / "train_summary.json").exists():
        return None
    r = {"dir": d, "summary": load_json(d / "train_summary.json"), "history": load_json(d / "history.json")}
    if (d / "eval" / "metrics.json").exists():
        r["metrics"] = load_json(d / "eval" / "metrics.json")
        r["per_class"] = load_json(d / "eval" / "per_class.json")
        r["pred"] = np.load(d / "eval" / "test_pred.npy")
        r["cm"] = np.load(d / "eval" / "confusion_matrix.npy")
    return r


def class_names():
    df = pd.read_csv(CLASSES_CSV)
    return df.name.tolist()


# ------------------------------------------------------------------ figures
def fig_class_distribution(path):
    _, y = np.load(cache_path("train")[0], mmap_mode="r"), np.load(cache_path("train")[1])
    _, sy = load_synthetic()
    nc = int(y.max()) + 1
    before = np.bincount(y, minlength=nc)
    after = before + (np.bincount(sy, minlength=nc) if sy is not None else 0)
    order = np.argsort(-before)
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(np.arange(nc), after[order], color="#9CC3E0", label="after autoencoder balancing")
    ax.bar(np.arange(nc), before[order], color="#2B7BB9", label="real training images (after 1,000 cap)")
    ax.set_xlabel("class (sorted by number of real training images)")
    ax.set_ylabel("training images")
    ax.set_xlim(-1, nc)
    ax.legend(frameon=False)
    ax.set_title("Training-set class distribution before and after balancing")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_curves(runs, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, r in runs.items():
        h = pd.DataFrame(r["history"])
        c = COL.get(key, "k")
        axes[0].plot(h.epoch, h.train_ce, "--", color=c, label=f"{LABEL.get(key, key)} train CE")
        axes[0].plot(h.epoch, h.val_loss, "-", color=c, label=f"{LABEL.get(key, key)} val loss")
        axes[1].plot(h.epoch, h.train_acc * 100, "--", color=c, label=f"{LABEL.get(key, key)} train")
        axes[1].plot(h.epoch, h.val_acc * 100, "-", color=c, label=f"{LABEL.get(key, key)} val")
        be = r["summary"]["best_epoch"]
        axes[1].axvline(be, color=c, lw=0.8, alpha=0.5)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy (%)"); axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_confusion(cm, path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted class"); ax.set_ylabel("true class")
    ax.set_title("Baseline confusion matrix (row-normalised, 82 classes)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_per_class_f1(f1, names, path):
    order = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(np.arange(len(f1)), np.array(f1)[order] * 100, color="#2B7BB9")
    ax.set_ylabel("F1 (%)"); ax.set_xlabel("class (sorted by F1)")
    for k in list(order[:3]) + list(order[-3:]):
        pos = int(np.where(order == k)[0][0])
        ax.annotate(names[k][:20], (pos, f1[k] * 100), fontsize=7, rotation=90, va="bottom", ha="center")
    ax.set_title("Baseline per-class F1 on the test set")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_f1_delta(f1_base, f1_imp, path):
    delta = (np.array(f1_imp) - np.array(f1_base)) * 100
    order = np.argsort(delta)
    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.bar(np.arange(len(delta)), delta[order], color=["#C0504D" if d < 0 else "#2B7BB9" for d in delta[order]])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("F1 change (pp)"); ax.set_xlabel("class (sorted by change)")
    ax.set_title("Per-class F1 change on the clean test set: EnvAug+JSD minus baseline")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def env_tables(env):
    """Return per-model per-shift mean accuracy (over severities) and per-severity seen/unseen means."""
    models = list(env["clean"].keys())
    rows = {}
    for m in models:
        for variant in ("acc", "acc_adabn"):
            if variant not in env["clean"][m]:
                continue
            key = m + ("+adabn" if variant == "acc_adabn" else "")
            per_shift = {s: float(np.mean([env["shifts"][f"{s}/{v}"][m][variant] for v in C.SEVERITIES]))
                         for s in C.SHIFTS if all(f"{s}/{v}" in env["shifts"] for v in C.SEVERITIES)}
            f1_all = float(np.mean([env["shifts"][k][m][variant.replace("acc", "f1")] for k in env["shifts"]]))
            sev = {}
            for grp, shifts in (("seen", C.SEEN), ("unseen", C.UNSEEN)):
                sev[grp] = [env["clean"][m][variant]] + [
                    float(np.mean([env["shifts"][f"{s}/{v}"][m][variant] for s in shifts])) for v in C.SEVERITIES]
            seen = float(np.mean([per_shift[s] for s in C.SEEN if s in per_shift]))
            unseen = float(np.mean([per_shift[s] for s in C.UNSEEN if s in per_shift]))
            allm = float(np.mean(list(per_shift.values())))
            clean = env["clean"][m][variant]
            rows[key] = {"clean_subset_acc": clean, "mCA_seen": seen, "mCA_unseen": unseen, "mCA_all": allm,
                         "macro_f1_under_shift": f1_all, "relative_robustness": allm / clean,
                         "accuracy_drop_pp": 100 * (clean - allm), "per_shift": per_shift, "by_severity": sev}
    return rows


def fig_accuracy_by_shift(rows, names, path):
    fig, ax = plt.subplots(figsize=(13, 4))
    w = 0.8 / len(names)
    for k, (key, run) in enumerate(names.items()):
        r = rows[run]
        vals = [r["per_shift"][s] * 100 for s in C.SHIFTS]
        ax.bar(np.arange(len(C.SHIFTS)) + (k - (len(names) - 1) / 2) * w, vals, w, color=COL[key],
               label=LABEL[key])
    ax.axvline(len(C.SEEN) - 0.5, color="k", lw=0.8, ls=":")
    ax.text(len(C.SEEN) - 0.4, ax.get_ylim()[1] * 0.97, "unseen →", fontsize=8, va="top")
    ax.set_xticks(np.arange(len(C.SHIFTS)))
    ax.set_xticklabels([s.replace("_", "\n") for s in C.SHIFTS], fontsize=8)
    ax.set_ylabel("accuracy (%), mean of 3 severities"); ax.legend(frameon=False)
    ax.set_title("IP102-Env accuracy per shift type")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_accuracy_vs_severity(rows, names, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, grp in zip(axes, ("seen", "unseen")):
        for key, run in names.items():
            ax.plot([0, 1, 2, 3], np.array(rows[run]["by_severity"][grp]) * 100, "o-", color=COL[key],
                    label=LABEL[key])
            if run + "+adabn" in rows:
                ax.plot([0, 1, 2, 3], np.array(rows[run + "+adabn"]["by_severity"][grp]) * 100, "o:",
                        color=COL[key], alpha=0.7, label=LABEL[key] + " + AdaBN")
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["clean", "1", "2", "3"])
        ax.set_xlabel("severity"); ax.set_title(f"{grp} shifts")
    axes[0].set_ylabel("accuracy (%)"); axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("Degradation with shift severity")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="baseline_resnet50")
    ap.add_argument("--improved", default="improved_resnet50")
    ap.add_argument("--augonly", default="improved_augonly_resnet50")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ensure_dirs()
    names = class_names()
    summary = {}
    for k in ("split_stats.json",):
        if (DATA_DIR / k).exists():
            summary["split_stats"] = load_json(DATA_DIR / k)
    if (CKPT_DIR / "autoencoder.json").exists():
        ae = load_json(CKPT_DIR / "autoencoder.json")
        ae.pop("mse_history", None)
        summary["autoencoder"] = ae
    seg = load_json(RESULTS_DIR / "segmentation_iou.json") if (RESULTS_DIR / "segmentation_iou.json").exists() else {}
    summary["segmentation"] = seg

    fig_class_distribution(FIG_DIR / "data_class_distribution.png")
    xt = np.load(cache_path("test")[0], mmap_mode="r")
    yt = np.load(cache_path("test")[1])
    env_fig([np.asarray(xt[i]) for i in (0, len(xt) // 2, len(xt) - 1)], FIG_DIR / "a3_env_augment_examples.png")
    C.fig_examples(np.asarray(xt[len(xt) // 3]), FIG_DIR / "a3_shift_benchmark_examples.png", idx=len(xt) // 3)

    runs = {k: load_run(n, args.seed) for k, n in
            (("baseline", args.baseline), ("augonly", args.augonly), ("improved", args.improved))}
    runs = {k: v for k, v in runs.items() if v is not None}
    for k, r in runs.items():
        s = dict(r["summary"]); s.pop("env", None)
        summary[k] = {"run": r["dir"].parent.name, "train": s, "env_info": r["summary"].get("env"),
                      "test": r.get("metrics")}

    # ---------------- A2
    b = runs.get("baseline")
    if b and "metrics" in b:
        m = b["metrics"]
        rep = {"test_accuracy": pct(m["accuracy"]), "precision": pct(m["macro_precision"]),
               "recall": pct(m["macro_recall"]), "train_accuracy": pct(m["train_accuracy"]),
               "iou": pct(seg.get("mean_iou"))}
        lines = ["| Evaluation metric | Original paper | Reproduced model | Difference (pp) |", "|---|---|---|---|"]
        label = {"test_accuracy": "Testing accuracy (%)", "precision": "Precision (%)", "recall": "Recall (%)",
                 "train_accuracy": "Training accuracy (%)", "iou": "Mean IoU, segmentation (%)"}
        for k2 in ("test_accuracy", "precision", "recall", "train_accuracy", "iou"):
            diff = None if rep[k2] is None else rep[k2] - PAPER[k2]
            lines.append(f"| {label[k2]} | {PAPER[k2]:.2f} | {f2(rep[k2])} | {'' if diff is None else f'{diff:+.2f}'} |")
        lines.append(f"| Macro F1 / Top-5 accuracy (%) | not reported | {pct(m['macro_f1']):.2f} / "
                     f"{pct(m['top5_accuracy']):.2f} | – |")
        f1 = np.array(b["per_class"]["f1"])
        order = np.argsort(f1)
        weak = [(names[i], float(round(100 * f1[i], 1))) for i in order[:5]]
        strong = [(names[i], float(round(100 * f1[i], 1))) for i in order[-5:][::-1]]
        lines += ["", f"Weakest classes (F1 %): {weak}", f"Strongest classes (F1 %): {strong}"]
        (RESULTS_DIR / "a2_paper_vs_reproduced.md").write_text("\n".join(lines) + "\n")
        summary["a2"] = {"reproduced": rep, "paper": PAPER, "weakest_classes": weak, "strongest_classes": strong}
        fig_curves({"baseline": b}, FIG_DIR / "a2_training_curves.png", "Baseline training and validation curves")
        fig_confusion(b["cm"], FIG_DIR / "a2_confusion_matrix.png")
        fig_per_class_f1(f1, names, FIG_DIR / "a2_per_class_f1.png")

    # ---------------- A3
    i = runs.get("improved")
    env_path = RESULTS_DIR / "env_results.json"
    if b and i and "metrics" in i:
        mb, mi = b["metrics"], i["metrics"]
        env_rows = env_tables(load_json(env_path)) if env_path.exists() else {}
        bn, iname = b["dir"].parent.name, i["dir"].parent.name
        lines = ["## Main comparison (clean metrics on the full test set; mCA on the IP102-Env subset)", "",
                 "| Evaluation metric | Baseline | Improved (EnvAug+JSD) | Change |", "|---|---|---|---|"]

        def row(label, vb, vi, scale=100.0, fmt="{:.2f}"):
            if vb is None or vi is None:
                return
            lines.append(f"| {label} | {fmt.format(vb * scale)} | {fmt.format(vi * scale)} | "
                         f"{(vi - vb) * scale:+.2f} |")
        row("Accuracy (%)", mb["accuracy"], mi["accuracy"])
        row("Macro precision (%)", mb["macro_precision"], mi["macro_precision"])
        row("Macro recall (%)", mb["macro_recall"], mi["macro_recall"])
        row("Macro F1 (%)", mb["macro_f1"], mi["macro_f1"])
        row("Top-5 accuracy (%)", mb["top5_accuracy"], mi["top5_accuracy"])
        if env_rows:
            eb, ei = env_rows[bn], env_rows[iname]
            row("mCA, seen shifts (%)", eb["mCA_seen"], ei["mCA_seen"])
            row("mCA, unseen shifts (%)", eb["mCA_unseen"], ei["mCA_unseen"])
            row("mCA, all shifts (%)", eb["mCA_all"], ei["mCA_all"])
            row("Macro F1 under shift (%)", eb["macro_f1_under_shift"], ei["macro_f1_under_shift"])
            row("Relative robustness", eb["relative_robustness"], ei["relative_robustness"], 1.0, "{:.3f}")
        tb, ti_ = b["summary"]["mean_epoch_time_s"], i["summary"]["mean_epoch_time_s"]
        lines.append(f"| Train time per epoch (s) | {tb:.0f} | {ti_:.0f} | ×{ti_ / tb:.2f} |")

        # McNemar on clean test predictions
        cb, ci = b["pred"] == yt, i["pred"] == yt
        n01, n10 = int((cb & ~ci).sum()), int((~cb & ci).sum())
        p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        lines += ["", f"McNemar exact test (clean test set, n={len(yt)}): baseline right/improved wrong = {n01}, "
                      f"baseline wrong/improved right = {n10}, p = {p:.4g}"]
        summary["a3"] = {"mcnemar": {"b_right_i_wrong": n01, "b_wrong_i_right": n10, "p_value": p}}

        if env_rows:
            lines += ["", f"## Ablation (IP102-Env test subset, n = {load_json(env_path)['test_subset_n']})", "",
                      "| Model | Clean acc. (%) | mCA seen (%) | mCA unseen (%) | mCA all (%) |", "|---|---|---|---|---|"]
            abl = [("Baseline", bn), ("Baseline + AdaBN", bn + "+adabn")]
            if "augonly" in runs:
                abl.append(("EnvAug", runs["augonly"]["dir"].parent.name))
            abl += [("EnvAug + JSD (proposed)", iname), ("EnvAug + JSD + AdaBN", iname + "+adabn")]
            for lab, k in abl:
                if k in env_rows:
                    e = env_rows[k]
                    lines.append(f"| {lab} | {100 * e['clean_subset_acc']:.2f} | {100 * e['mCA_seen']:.2f} | "
                                 f"{100 * e['mCA_unseen']:.2f} | {100 * e['mCA_all']:.2f} |")
            lines += ["", "## Accuracy per shift (%, mean of 3 severities)", "",
                      "| Shift | group | " + " | ".join(k for _, k in abl if k in env_rows) + " |",
                      "|---|---|" + "---|" * sum(k in env_rows for _, k in abl)]
            for s in C.SHIFTS:
                lines.append(f"| {s} | {'seen' if s in C.SEEN else 'unseen'} | " + " | ".join(
                    f"{100 * env_rows[k]['per_shift'][s]:.2f}" for _, k in abl if k in env_rows) + " |")
            summary["a3"]["env"] = {k: {kk: vv for kk, vv in v.items()} for k, v in env_rows.items()}
            plot_names = {k: runs[k]["dir"].parent.name for k in ("baseline", "augonly", "improved") if k in runs}
            fig_accuracy_by_shift(env_rows, plot_names, FIG_DIR / "a3_accuracy_by_shift.png")
            fig_accuracy_vs_severity(env_rows, {k: v for k, v in plot_names.items() if k != "augonly"},
                                     FIG_DIR / "a3_accuracy_vs_severity.png")
        (RESULTS_DIR / "a3_comparison.md").write_text("\n".join(lines) + "\n")
        fig_curves({k: runs[k] for k in ("baseline", "improved")}, FIG_DIR / "a3_training_curves.png",
                   "Training curves: baseline vs EnvAug+JSD")
        fig_f1_delta(b["per_class"]["f1"], i["per_class"]["f1"], FIG_DIR / "a3_per_class_f1_delta.png")

    save_json(summary, RESULTS_DIR / "summary.json")
    print("report written to", RESULTS_DIR, "and", FIG_DIR)


if __name__ == "__main__":
    main()
