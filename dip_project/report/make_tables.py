"""Writes report/tables.tex from results/*.json so every number in the report
comes straight from the experiment outputs."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
J = lambda n: json.load(open(os.path.join(R, n + ".json")))  # noqa: E731
out = []


def tab(name, body):
    out.append(f"\\newcommand{{\\{name}}}{{%\n{body}}}\n")


def num(name, val):
    out.append(f"\\newcommand{{\\{name}}}{{{val}}}\n")


# E1 denoising
d = J("e1_denoise")
rows = []
for noise, nn in (("gaussian_s20", "Gaussian $\\sigma{=}20$"), ("salt_pepper_5", "Salt \\& pepper 5\\%")):
    for r in [x for x in d if x["noise"] == noise and (x["filter"] == "none" or x["ksize"] in (3, 5, 9))]:
        f = "noisy input" if r["filter"] == "none" else f"{r['filter'].capitalize()} {r['ksize']}$\\times${r['ksize']}" \
            if r["filter"] != "bilateral" else f"Bilateral $d{{=}}{r['ksize']}$"
        rows.append(f"{nn} & {f} & {r['psnr']:.2f} & {r['ssim']:.3f} & {r['mse']:.1f} & {r['edge_corr']:.3f} & {r['ms']:.2f}\\\\")
    rows.append("\\midrule")
tab("TabDenoise", "\n".join(rows[:-1]))

# E2 enhancement
rows = [f"{r['method'].replace('dark (no enhancement)', 'darkened input')} & {r['psnr']:.2f} & {r['ssim']:.3f} & "
        f"{r['mse']:.0f} & {r['L_std']:.1f}\\\\" for r in J("e2_enhance")]
tab("TabEnhance", "\n".join(rows))

# E3 segmentation
s = J("e3_segmentation")
rows = []
for k, v in s.items():
    name = k.replace("ours: ", "Ours: ").replace("%", "\\%")
    b = "\\textbf" if k == "ours: full pipeline" else ""
    cells = [f"{v['mean_iou']:.3f}", f"{v['median_iou']:.3f}", f"{v['mean_dice']:.3f}",
             f"{v['P/R@0.3']:.3f}", f"{v['P/R@0.5']:.3f}", f"{v['P/R@0.7']:.3f}", f"{v['ms_per_image']:.1f}"]
    rows.append(f"{name} & " + " & ".join(f"{b}{{{c}}}" if b else c for c in cells) + "\\\\")
tab("TabSeg", "\n".join(rows))
num("SegIoU", f"{s['ours: full pipeline']['mean_iou']:.3f}")
num("SegIoUnoGC", f"{s['ours: no GrabCut']['mean_iou']:.3f}")
num("SegDice", f"{s['ours: full pipeline']['mean_dice']:.3f}")
num("SegPR", f"{s['ours: full pipeline']['P/R@0.5'] * 100:.1f}")
num("SegPRnoGC", f"{s['ours: no GrabCut']['P/R@0.5'] * 100:.1f}")
num("CentreIoU", f"{s['centre box (50%)']['mean_iou']:.3f}")
num("CentrePR", f"{s['centre box (50%)']['P/R@0.5'] * 100:.1f}")
num("SegMs", f"{s['ours: full pipeline']['ms_per_image']:.0f}")
num("SegMsnoGC", f"{s['ours: no GrabCut']['ms_per_image']:.0f}")

# E4 classification
c = J("e4_classification")
rows = []
for k, v in c["results"].items():
    b = "\\textbf" if k.endswith("(final)") else ""
    cells = [f"{v['accuracy'] * 100:.1f}", f"{v['macro_precision'] * 100:.1f}", f"{v['macro_recall'] * 100:.1f}",
             f"{v['macro_f1'] * 100:.1f}", f"{v['cv_acc'] * 100:.1f}"]
    rows.append(f"{k} & " + " & ".join(f"{b}{{{x}}}" if b else x for x in cells) + "\\\\")
tab("TabCls", "\n".join(rows))
fin = c["results"]["whole image + pipeline ROI (final)"]
num("ClsAcc", f"{fin['accuracy'] * 100:.1f}")
num("ClsF", f"{fin['macro_f1'] * 100:.1f}")
num("ClsWhole", f"{c['results']['whole image only']['accuracy'] * 100:.1f}")
num("ClsRoi", f"{c['results']['pipeline ROI only']['accuracy'] * 100:.1f}")
num("ClsGT", f"{c['results']['whole image + ground-truth ROI (oracle)']['accuracy'] * 100:.1f}")
rows = [f"{k} & {c['feature_dims'].get(k.replace(' only', ''), '')} & {v * 100:.1f}\\\\" for k, v in c["ablation"].items()]
tab("TabAbl", "\n".join(rows))
rows = [f"{n.replace('_', ' ')} & {fin['per_class_precision'][n] * 100:.0f} & {fin['per_class_recall'][n] * 100:.0f}\\\\"
        for n in c["names"]]
tab("TabPerClass", "\n".join(rows))

# E5 sensitivity (selected rows)
s5 = J("e5_sensitivity")
rows = []
for g, L in s5.items():
    for r in L:
        p = ", ".join(f"{k}={v}" for k, v in r["params"].items()).replace("_", "\\_")
        rows.append(f"{g} & \\texttt{{{p}}} & {r['mean_iou']:.3f} & {r['P/R@0.5']:.3f} & {r['ms_per_image']:.1f}\\\\")
    rows.append("\\midrule")
tab("TabSens", "\n".join(rows[:-1]))

# E6 edge cases
e = J("e6_edge_cases")
nice = {"clean|auto": "Clean (reference)", "clean|none": "Clean, enhancement off", "clean|clahe": "Clean, CLAHE always on",
        "low_light|auto": "Low light ($\\gamma{=}2.2$, $\\times0.5$), auto", "low_light|none": "Low light, enhancement off",
        "low_light|clahe": "Low light, CLAHE always on", "motion_blur|auto": "Motion blur (15 px)",
        "gaussian_noise|auto": "Gaussian noise ($\\sigma{=}25$)", "occlusion|auto": "Occlusion (36\\% of pest box)",
        "rotation|auto": "Rotation 30$^\\circ$", "small_scale|auto": "Small scale (40\\%)",
        "cluttered background (top 25%)": "Cluttered background (top 25\\%)",
        "plain background (bottom 25%)": "Plain background (bottom 25\\%)"}
rows = [f"{nice[k]} & {v['n']} & {v['mean_iou']:.3f} & {v['P/R@0.5']:.3f} & {v['accuracy'] * 100:.1f}\\\\"
        for k, v in e.items()]
tab("TabEdge", "\n".join(rows))

# runtime
rt = J("runtime")
tab("TabRuntime", "\n".join(f"{k} & {v:.1f}\\\\" for k, v in rt.items()) +
    f"\n\\midrule\ntotal & {sum(rt.values()):.1f}\\\\")

open(os.path.join(HERE, "tables.tex"), "w").write("".join(out))
print("tables.tex written")
