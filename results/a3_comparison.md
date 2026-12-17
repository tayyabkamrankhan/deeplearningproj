## Main comparison (clean metrics on the full test set; mCA on the IP102-Env subset)

| Evaluation metric | Baseline | Improved (EnvAug+JSD) | Change |
|---|---|---|---|
| Accuracy (%) | 67.39 | 71.74 | +4.35 |
| Macro precision (%) | 62.60 | 67.81 | +5.22 |
| Macro recall (%) | 62.72 | 65.98 | +3.26 |
| Macro F1 (%) | 61.36 | 65.78 | +4.42 |
| Top-5 accuracy (%) | 91.00 | 92.29 | +1.29 |
| mCA, seen shifts (%) | 55.84 | 68.30 | +12.46 |
| mCA, unseen shifts (%) | 47.77 | 57.75 | +9.98 |
| mCA, all shifts (%) | 52.17 | 63.51 | +11.33 |
| Macro F1 under shift (%) | 46.42 | 57.56 | +11.14 |
| Relative robustness | 0.767 | 0.883 | +0.12 |
| Train time per epoch (s) | 154 | 517 | ×3.36 |

McNemar exact test (clean test set, n=21699): baseline right/improved wrong = 1184, baseline wrong/improved right = 2128, p = 3.706e-61

## Ablation (IP102-Env test subset, n = 5000)

| Model | Clean acc. (%) | mCA seen (%) | mCA unseen (%) | mCA all (%) |
|---|---|---|---|---|
| Baseline | 68.06 | 55.84 | 47.77 | 52.17 |
| Baseline + AdaBN | 65.10 | 54.92 | 49.40 | 52.41 |
| EnvAug | 70.06 | 63.97 | 53.59 | 59.25 |
| EnvAug + JSD (proposed) | 71.96 | 68.30 | 57.75 | 63.51 |
| EnvAug + JSD + AdaBN | 69.42 | 63.71 | 58.55 | 61.36 |

## Accuracy per shift (%, mean of 3 severities)

| Shift | group | baseline_resnet50 | baseline_resnet50+adabn | improved_augonly_resnet50 | improved_resnet50 | improved_resnet50+adabn |
|---|---|---|---|---|---|---|
| low_light | seen | 62.86 | 61.06 | 67.60 | 70.22 | 67.41 |
| over_exposure | seen | 52.88 | 51.62 | 59.67 | 64.52 | 58.91 |
| low_contrast | seen | 60.05 | 60.54 | 67.31 | 70.67 | 68.05 |
| gaussian_blur | seen | 41.11 | 41.37 | 56.11 | 64.03 | 57.24 |
| gaussian_noise | seen | 51.53 | 51.61 | 64.13 | 68.65 | 61.85 |
| shadow | seen | 66.63 | 63.32 | 68.99 | 71.71 | 68.77 |
| motion_blur | unseen | 29.93 | 36.37 | 38.30 | 39.86 | 47.07 |
| jpeg | unseen | 41.30 | 45.41 | 48.53 | 55.06 | 57.13 |
| fog | unseen | 65.42 | 64.39 | 69.05 | 71.55 | 69.41 |
| color_cast | unseen | 63.76 | 61.57 | 66.41 | 69.48 | 67.31 |
| low_resolution | unseen | 38.45 | 39.25 | 45.69 | 52.82 | 51.82 |
