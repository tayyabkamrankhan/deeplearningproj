# IP102 pest classification: baseline reproduction (A02) and environmental robustness (A03)

> **Digital Image Processing Lab (CEN 444) semester project:** see [`dip_project/`](dip_project/), a classical
> OpenCV pipeline for pest localisation and classification on IP102, with its report and demo.

Deep Learning, BSCS 7A, Bahria University Islamabad. Muhammad Tayyab Kamran (01-134232-253).

* **Assignment 02** reproduces Venkateswara & Padmanabhan (2025), *Deep learning based agricultural pest
  monitoring and classification*, Scientific Reports 15:8684, on the IP102 dataset: 82-class subset,
  70/30 split, autoencoder class balancing, green-threshold + GrabCut segmentation, and an
  ImageNet-pretrained ResNet classifier with a dropout/batch-norm head.
* **Assignment 03** adds environmental augmentation (EnvAug), a Jensen–Shannon consistency loss and test-time
  batch-norm adaptation (AdaBN), and compares the models on clean test images and on **IP102-Env**, a seeded
  benchmark of 11 environmental shifts × 3 severities (6 shift types seen in training, 5 held out).

## Run everything

Open `notebooks/run_all.ipynb` in Google Colab (T4 GPU) or Kaggle and choose **Run all**. The first cell
explains the one-time dataset step (a Google Drive shortcut to the official IP102 folder). Every step is
resumable and skips work that is already done, so after a disconnect you simply run it again.
The notebook ends by writing `ip102_results.zip` with all tables, figures and run summaries.

Command-line equivalent (`WORK_DIR` holds outputs, `CACHE_DIR` the resized-image cache):

```bash
pip install -r requirements.txt
export WORK_DIR=work CACHE_DIR=work/cache
python -m src.data --config configs/baseline_resnet50.yaml --ip102-root /path/to/ip102_v1.1
python -m src.autoencoder --config configs/baseline_resnet50.yaml
python -m src.segment --detection-root /path/to/IP102/Detection --n 300
python -m src.train --config configs/baseline_resnet50.yaml
python -m src.train --config configs/improved_resnet50.yaml
python -m src.train --config configs/improved_augonly_resnet50.yaml
python -m src.evaluate --runs baseline_resnet50 improved_resnet50 improved_augonly_resnet50 --env --adabn
python -m src.report
```

## Layout

| Path | Purpose |
|---|---|
| `src/data.py` | IP102 parsing, 82-class selection, stratified splits, 1,000 cap, 224×224 uint8 cache |
| `src/autoencoder.py` | 6-conv/6-deconv autoencoder (256-d latent) and synthetic minority images with VGG19 feature refinement |
| `src/segment.py` | green-threshold + GrabCut segmentation and IoU against IP102 detection boxes |
| `src/models.py` | ResNet backbone + dropout/BN head; `adapt_batchnorm` (AdaBN) |
| `src/env_augment.py` | EnvAug operations (light, contrast/saturation, blur, noise, shadow, vegetation, viewpoint) |
| `src/corruptions.py` | IP102-Env benchmark shifts |
| `src/train.py` | training with AMP, gradient accumulation, early stopping, JSD loss, resumable checkpoints |
| `src/evaluate.py` | clean metrics, training accuracy, IP102-Env with and without AdaBN |
| `src/report.py` | result tables (`results/*.md`), `results/summary.json` and all report figures |
| `configs/` | baseline, improved and ablation configs (ResNet-50 default; ResNet-152 variants included) |

## Configuration notes

* ResNet-50 at 224×224 is the default so that all three training runs and the benchmark fit on a free T4.
  `configs/*_resnet152.yaml` switch to the paper's final backbone.
* Synthetic images are generated from the training split only, so no test image influences training.
* Segmentation is evaluated as a separate component; the classifier is trained on whole images because
  running GrabCut on ~70,000 images is not feasible on a two-core Colab CPU.

## Fixes after the first run (17 Dec 2026)

* The autoencoder diverged to NaN under mixed precision, so every synthetic image was black. It now
  trains in full precision with gradient clipping and stops with an error if the loss or the generated
  images are not finite.
* Early stopping and checkpoint selection now use validation accuracy (`train.monitor: val_acc`);
  validation loss rose from epoch 3 while accuracy kept improving, which stopped the baseline too early.

To re-run with the fixes, delete these from `MyDrive/ip102_work` and run the notebook again (the resized
cache and the split are reused): `data/synth_x.npy`, `data/synth_y.npy`, `data/synth.done`,
`data/synth_progress.json`, `checkpoints/`, `runs/`, `results/env_results.json`.

## Results (first full run, Tesla T4, seed 0)

The final paper is in `paper/` (PDF and Word). Result tables, run summaries and all figures are in `results/`.

| Model | Clean test accuracy | mCA, all IP102-Env shifts | Relative robustness |
|---|---|---|---|
| Baseline (reproduction, ResNet-50) | 67.39 % | 52.17 % | 0.767 |
| EnvAug | 69.64 % | 59.25 % | 0.846 |
| EnvAug + JSD (proposed) | 71.74 % | 63.51 % | 0.883 |

The original paper reports 84.95 % with ResNet-152. This run was affected by the two defects described above (blank
synthetic images, early stopping on validation loss); see the paper's Section 6.

## Attribution

Dataset: IP102 (Wu et al., CVPR 2019, https://github.com/xpwu95/IP102), free for academic use. Baseline method:
Venkateswara & Padmanabhan, Scientific Reports 15:8684 (2025). Pretrained ResNet-50 and VGG19 weights from
torchvision (ImageNet). Code and manuscript were written with the assistance of Claude (Anthropic), as disclosed in the paper.
