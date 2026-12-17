# Demo and viva notes

## Where everything is (`pipeline.py`)

| Request from the examiner | Where | Quickest live change |
|---|---|---|
| Change the filter / kernel size | `denoise()` line 107, `CFG["denoise"]`, `CFG["ksize"]` | `--set denoise=median ksize=7` |
| Bilateral sigmas | `CFG["bilateral_sigma_color"]`, `["bilateral_sigma_space"]` | `--set bilateral_sigma_color=100` |
| HE / CLAHE / clip limit / tiles | `enhance()` line 122 | `--set enhance=clahe clahe_clip=4 clahe_tile=16` |
| Colour space | `to_space()` line 144, `CFG["color_space"]` | `--set color_space=hsv` |
| Threshold method / value | `threshold()` line 205 | `--set threshold=global global_thresh=0.3` |
| Structuring element shape / size | `structuring_element()` line 232, `morphology()` line 245 | `--set se_shape=rect open_size=9 close_size=15` |
| Turn GrabCut off | `refine_grabcut()` line 273 | `--set grabcut=False` |
| Feature extraction | `extract_features()` line 324 | `--set hog_cell=8` changes the feature length, so the demo shows the stages and says the SVM must be retrained (`evaluate.py --only cls` after deleting `results/features.npz`, about 7 min) |
| Run on a dark / blurred image | `corrupt()` in `evaluate.py` | `--corrupt low_light` |

Good samples to open with (all correctly classified): `corn_borer_IP022000006.jpg`, `mole_cricket_IP015000008.jpg`,
`cicadellidae_IP102000063.jpg`, `prodenia_litura_IP087000005.jpg`, `legume_blister_beetle_IP051000001.jpg`.
Good failure to explain: `aphids_IP024000059.jpg`. GrabCut leaks into the leaf; `--set grabcut=False` gives a cleaner mask.

## Numbers to know

* 2,000 IP102 images, 10 classes, 150 train + 50 test per class; tuned on train only.
* Localisation: mean IoU 0.585, Dice 0.715, 67.4 % of boxes with IoU >= 0.5. A centre-box baseline gets 0.501.
* Classification: 48.8 % accuracy (chance 10 %). The ground-truth box would give 53.2 %.
* GrabCut: +0.022 IoU for about 15x the time (330 ms vs 21 ms per image).
* Denoising: bilateral is best on Gaussian noise (29.4 dB at d=9); a 3x3 median is best on salt and pepper (32.6 dB); bilateral is useless on salt and pepper.
* Worst case: small pests (IoU 0.337). Clutter costs 0.12 IoU.

## Likely questions and short answers

**Why a bilateral filter?** It weights neighbours by spatial distance *and* colour difference, so pixels across an edge get almost no weight. It smooths flat areas while keeping legs and antennae. Gaussian blurs edges equally in all directions; median is for impulse noise.

**Why not a bilateral filter for salt and pepper?** An impulse pixel differs strongly from its neighbours, so its range weight with them is near zero and it survives unchanged. The median is an order statistic and simply discards the outlier.

**Why CLAHE on the L channel of LAB, not on RGB?** Equalising R, G and B separately changes the ratios between them, so hues shift. LAB separates lightness from colour (a*, b*), so we change contrast without changing colour. CLAHE clips each tile's histogram, so it does not over-amplify noise like global HE.

**Why "auto" CLAHE?** On well-lit images CLAHE amplified soil and leaf texture, which then looked like foreground. It is applied only if mean L < 90 or std L < 40. The edge-case test showed it barely changes results in low light (honest negative result).

**How is the foreground map built?** Take a strip around the border, cluster its colours with k-means (k=3) as the background model, score every pixel by its distance to the nearest background colour in LAB, multiply by a centre prior, then smooth with a 15x15 Gaussian.

**Why Otsu?** It picks the threshold that maximises between-class variance, σB² = ω0·ω1·(μ0 − μ1)², separately for each image. Fixed thresholds work only in a narrow band (0.2–0.3) and collapse above it; adaptive thresholding fragments the pest's texture.

**Opening vs closing?** Opening = erosion then dilation: removes specks smaller than the element. Closing = dilation then erosion: fills gaps and joins parts. We open with 5x5 and close with 9x9. Larger elements remove thin legs (IoU drops to 0.488 with a 15/25 rectangle).

**Why an elliptical element?** Insect bodies are rounded; a square cuts corners off them and removes more appendages.

**What does GrabCut do?** It models foreground and background as two Gaussian mixture models and finds the labelling with minimum energy (data term + smoothness term) by graph cut. We seed it with our mask instead of a user-drawn rectangle.

**Why combine whole image + ROI features?** The ROI describes the pest; the whole image adds context (host plant, background). The ROI alone is no better than the whole image (43.4 vs 43.2 %) because a third of boxes are imperfect; together they reach 48.8 %.

**LBP?** Compare each pixel's neighbours on a circle (P=16, R=2) to the centre, form a binary code, and keep the rotation-invariant "uniform" patterns. The histogram describes texture and is invariant to monotonic brightness changes.

**HOG?** Gradient-orientation histograms in 16x16 cells, normalised over 2x2-cell blocks. They describe shape and outline.

**Hu moments?** Seven combinations of normalised central moments that do not change under translation, scale or rotation.

**Why an SVM with an RBF kernel?** It handles the non-linear 1,928-D features with few samples (1,500). C and gamma were chosen by 5-fold cross-validation on training data. Features are standardised first because the RBF kernel uses distances.

**PSNR / SSIM?** PSNR = 10 log10(255² / MSE), a pixel-error measure in dB. SSIM compares local luminance, contrast and structure (1 = identical) and matches perceived quality better.

**IoU / Dice?** IoU = intersection / union of the boxes; Dice = 2·IoU / (1 + IoU). With one box per image, precision = recall at a given IoU threshold.

**HSV scored higher than LAB on test images. Why not switch?** Design choices were fixed on training images. Picking based on test results would leak test data into the design and inflate the reported numbers.

**Biggest limitation?** It assumes one roughly centred pest whose colour differs from the border. Small pests, colonies and cluttered backgrounds fail, and kernel sizes are fixed in pixels.
