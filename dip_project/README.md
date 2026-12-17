# PestSeg-DIP: classical pest localisation and classification (CEN 444 DIP Lab project)

CEN 444 Digital Image Processing Lab, Fall 2026, BSCS 7A, Bahria University Islamabad (H-11).
Instructor: Mr. Ihtisham Ullah. Team: Muhammad Tayyab Kamran (01-134232-253), [add members].

A multi-stage OpenCV pipeline that finds an insect pest in a field photograph and names it.
It uses no deep learning. The stages are:

```
resize -> bilateral denoise -> CLAHE on LAB-L (auto) -> border k-means colour-contrast map
       -> Gaussian smoothing + centre prior -> Otsu -> opening/closing/fill/component selection
       -> GrabCut -> mask + box -> HSV hist + LBP + HOG + Hu + geometry -> RBF-SVM -> class
```

Report: [`report/report.pdf`](report/report.pdf), 17 pages with all 9 required sections.

## Results (500 unseen IP102 test images, 10 classes)

| | Value |
|---|---|
| Localisation mean box IoU / Dice | **0.585 / 0.715** (best baseline: centre box 0.501) |
| Boxes with IoU >= 0.5 | 67.4 % |
| 10-class accuracy / macro-F1 | **48.8 % / 48.4 %** (chance 10 %) |
| Runtime | ~0.33 s/image with GrabCut, ~21 ms without (1 CPU core) |

The full tables are in `results/*.json` and the charts in `results/figures/`.

## Setup

```bash
pip install -r dip_project/requirements.txt
```

## Live demo (no dataset needed)

```bash
python dip_project/demo.py dip_project/samples/corn_borer_IP022000006.jpg
python dip_project/demo.py any_new_photo.jpg                       # unseen image
python dip_project/demo.py dip_project/samples/ --no-show          # whole folder -> outputs/
```

Change any parameter live with `--set` (keys are in `CFG` at the top of `pipeline.py`):

```bash
--set denoise=median ksize=7              # filter type / kernel size
--set denoise=gaussian ksize=9
--set threshold=global global_thresh=0.3  # global instead of Otsu
--set threshold=adaptive adaptive_block=51
--set se_shape=rect open_size=9 close_size=15   # structuring element
--set color_space=hsv                     # rgb | hsv | lab
--set enhance=clahe clahe_clip=4 clahe_tile=8
--set grabcut=False                       # 15x faster
--corrupt low_light                       # also motion_blur, gaussian_noise, rotation, small_scale
```

## Reproduce every number in the report

```bash
python dip_project/prepare_data.py --out data/ip102_subset     # downloads only the 2,000 images used
python dip_project/evaluate.py --data data/ip102_subset        # E1-E6, about 35 min on 2 cores
python dip_project/make_figures.py
python dip_project/report/make_tables.py                       # tables.tex for the LaTeX report
```

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | All stages, the `CFG` parameters and the metrics (IoU, Dice, PSNR, MSE) |
| `demo.py` | Stage-by-stage figure and class prediction for any image, with live `--set` overrides |
| `evaluate.py` | Experiments E1-E6: denoising, enhancement, segmentation, classification, sensitivity, edge cases |
| `make_figures.py` | Report charts from the result JSON files |
| `prepare_data.py`, `manifest.csv` | Fixed 2,000-image IP102 subset (seed 0) and its downloader |
| `samples/`, `outputs/` | 10 unseen test images (one per class) and their stage-by-stage outputs |
| `results/svm_final.joblib` | Trained classifier used by the demo |
| `report/` | LaTeX source and the PDF report |

## Data

IP102 (Wu et al., CVPR 2019), detection subset in YOLO format from
https://github.com/phtrungagu321o/yolov5_ip102. We use 10 classes with 150 training and 50 test
single-pest images each, taken from the official train/test split. Parameters were tuned on
training images only.
