"""
Download the 2,000-image IP102 subset used in this project (10 classes,
150 train + 50 test single-pest images per class) together with the
ground-truth boxes, without downloading the whole 780 MB dataset.

Source: IP102 detection subset in YOLO format, mirrored at
https://github.com/phtrungagu321o/yolov5_ip102 (images and labels of
Wu et al., "IP102: A Large-Scale Benchmark Dataset for Insect Pest
Recognition", CVPR 2019).

Usage:
    python dip_project/prepare_data.py --out data/ip102_subset
The file list is fixed in dip_project/manifest.csv (selected with seed 0).
"""
import argparse
import csv
import os
import subprocess

REPO = "https://github.com/phtrungagu321o/yolov5_ip102"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ip102_subset")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(HERE, "manifest.csv"))))
    if not os.path.isdir(os.path.join(a.out, ".git")):
        subprocess.check_call(["git", "clone", "--depth", "1", "--filter=blob:none",
                               "--no-checkout", REPO, a.out])
    paths = ["data.yaml"]
    for r in rows:
        paths += [r["image"], r["label"]]
    subprocess.check_call(["git", "-C", a.out, "sparse-checkout", "init", "--no-cone"])
    with open(os.path.join(a.out, ".git", "info", "sparse-checkout"), "w") as f:
        f.write("\n".join("/" + p for p in paths) + "\n")
    subprocess.check_call(["git", "-C", a.out, "checkout"])
    print(f"done: {len(rows)} images in {a.out}")


if __name__ == "__main__":
    main()
