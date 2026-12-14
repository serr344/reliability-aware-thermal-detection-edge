"""QARL image-quality and local thermal-contrast features (proposal Sec. 6.3).

Global (one value per image and condition, shared by all its boxes; B6 uses only these):
  g_blur     : variance of the Laplacian (low = blurred)
  g_noise    : std of the residual image - median_3x3(image) (high = noisy / impulse pixels)
  g_contrast : std of the intensities (RMS contrast; low = low contrast)
Local (per box):
  l_diff     : mean intensity inside the box - mean intensity of the surrounding ring (signed)
  l_absdiff  : |l_diff|
  The ring is the box enlarged 1.5x around its centre, minus the box interior, clipped to the image.
  A person in a thermal image is usually warmer (brighter) than its surroundings.

Input : runs/features/meta_<split>.csv (for the detection keys and boxes are re-read from the tables)
Output: runs/features/quality_<split>.csv - one row per detection, same keys as meta_<split>.csv

Usage:
  py src/quality.py
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from match import image_path
from paths import PRECISIONS, run_dirs

TABLES = Path("runs/tables")
OUT = Path("runs/features")
KEYS = ["image", "condition", "seed", "det_id", "label"]
RING = 1.5


def global_quality(gray):
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    resid = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float64)
    return {"g_blur": lap.var(), "g_noise": resid.std(), "g_contrast": gray.std()}


def local_contrast(gray, box):
    H, W = gray.shape
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    bx1, by1 = int(np.clip(np.floor(x1), 0, W - 1)), int(np.clip(np.floor(y1), 0, H - 1))
    bx2, by2 = int(np.clip(np.ceil(x2), bx1 + 1, W)), int(np.clip(np.ceil(y2), by1 + 1, H))
    rx1, ry1 = int(np.clip(np.floor(cx - RING * w / 2), 0, W - 1)), int(np.clip(np.floor(cy - RING * h / 2), 0, H - 1))
    rx2, ry2 = int(np.clip(np.ceil(cx + RING * w / 2), rx1 + 1, W)), int(np.clip(np.ceil(cy + RING * h / 2), ry1 + 1, H))
    inner = gray[by1:by2, bx1:bx2]
    outer = gray[ry1:ry2, rx1:rx2]
    ring_sum, ring_n = outer.sum() - inner.sum(), outer.size - inner.size
    ring_mean = ring_sum / ring_n if ring_n > 0 else inner.mean()   # box touching all borders: no ring
    d = inner.mean() - ring_mean
    return {"l_diff": d, "l_absdiff": abs(d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--run", "--precision", dest="precision", default="fp32", choices=PRECISIONS,
                    help="fp32 = main analysis; int8 = Pi INT8 detections (E4); e8_* = sensitivity runs (E8)")
    a = ap.parse_args()
    global TABLES, OUT
    TABLES = run_dirs(a.precision)["tables"]
    OUT = run_dirs(a.precision)["features"]

    rows = []
    for fn in sorted(glob.glob(str(TABLES / f"det_{a.split}_*_s*.csv"))):
        df = pd.read_csv(fn)
        df = df[df["label"] != -1]                      # same rows as meta_<split>.csv
        cache = {}
        for r in df.itertuples(index=False):
            if r.image not in cache:
                img = cv2.imread(str(image_path(a.split, r.condition, r.image)), cv2.IMREAD_GRAYSCALE)
                gray = img.astype(np.float64)
                cache = {r.image: (gray, global_quality(gray))}   # rows are grouped by image
            gray, g = cache[r.image]
            rows.append({"image": r.image, "condition": r.condition, "seed": r.seed, "det_id": r.det_id,
                         "label": r.label, **g, **local_contrast(gray, (r.x1, r.y1, r.x2, r.y2))})
        print(f"{Path(fn).name:<45} {len(df):6d} detections", flush=True)

    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"quality_{a.split}.csv"
    out.to_csv(path, index=False)
    print(f"\n{len(out)} detections x {len(out.columns) - len(KEYS)} quality features -> {path}")
    print("\nmean per class (1 = correct, 0 = incorrect):")
    print(out.groupby("label")[["g_blur", "g_noise", "g_contrast", "l_diff", "l_absdiff"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
