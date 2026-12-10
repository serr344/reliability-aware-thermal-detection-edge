"""QARL+ box-level features (EXPLORATORY, not in the proposal; defined 2026-12-10 before any run).

Motivation (val analysis, 2026-12-10): 58 % of the incorrect detections that QARL labels "reliable" are
poorly localised boxes on a real person (IoU 0.1-0.5), and global quality says how degraded the image is,
not which box is wrong. Two groups of per-box features:

G1 - localisation agreement with the thermal blob ("is the box on the warm person, and well placed?")
  window = box enlarged 2x around its centre (clipped); ring = window minus the box
  hot pixels = window pixels > ring mean + 1.0 x ring std (fixed, chosen before running)
  blob = the connected hot component (8-connectivity) with the most pixels inside the box
  a_iou    : IoU between the blob's bounding box and the detection box
  a_offset : distance blob centroid -> box centre / box diagonal (capped at 2)
  a_inside : share of the blob's pixels that lie inside the box
  a_fill   : share of the box's pixels that belong to the blob
  (no hot pixel inside the box -> a_iou 0, a_offset 2, a_inside 0, a_fill 0)

G2 - box-level quality ("is this box region degraded?"); maps are computed on the whole image, then read
inside the box, so no border effects from tiny crops
  q_blur     : variance of the Laplacian inside the box
  q_blur_rel : q_blur / image-level Laplacian variance (g_blur)
  q_noise    : std of (image - median_3x3) inside the box
  q_edge     : mean Sobel gradient magnitude inside the box

Input : runs/tables/det_<split>_*_s*.csv (boxes), images via match.image_path
Output: runs/features/qarl_plus_<split>.csv (same keys and rows as meta_<split>.csv)
Usage : py src/qarl_plus_features.py
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from match import image_path

TABLES = Path("runs/tables")
OUT = Path("runs/features")
KEYS = ["image", "condition", "seed", "det_id", "label"]
WIN, HOT_K, OFFSET_CAP = 2.0, 1.0, 2.0
G1 = ["a_iou", "a_offset", "a_inside", "a_fill"]
G2 = ["q_blur", "q_blur_rel", "q_noise", "q_edge"]


def maps(gray):
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    resid = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float64)
    gx, gy = cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    return {"lap": lap, "resid": resid, "grad": np.hypot(gx, gy), "g_blur": lap.var()}


def int_box(x1, y1, x2, y2, W, H):
    bx1, by1 = int(np.clip(np.floor(x1), 0, W - 1)), int(np.clip(np.floor(y1), 0, H - 1))
    return bx1, by1, int(np.clip(np.ceil(x2), bx1 + 1, W)), int(np.clip(np.ceil(y2), by1 + 1, H))


def box_features(gray, m, box):
    H, W = gray.shape
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    bx1, by1, bx2, by2 = int_box(x1, y1, x2, y2, W, H)
    wx1, wy1, wx2, wy2 = int_box(cx - WIN * w / 2, cy - WIN * h / 2, cx + WIN * w / 2, cy + WIN * h / 2, W, H)

    # ---- G2: box-level quality
    sl = (slice(by1, by2), slice(bx1, bx2))
    q_blur = float(m["lap"][sl].var())
    f = {"q_blur": q_blur, "q_blur_rel": q_blur / (m["g_blur"] + 1e-6),
         "q_noise": float(m["resid"][sl].std()), "q_edge": float(m["grad"][sl].mean())}

    # ---- G1: hot blob in the window
    win = gray[wy1:wy2, wx1:wx2]
    inbox = np.zeros(win.shape, bool)
    inbox[by1 - wy1:by2 - wy1, bx1 - wx1:bx2 - wx1] = True
    ring = win[~inbox] if (~inbox).any() else win.ravel()
    hot = (win > ring.mean() + HOT_K * ring.std()).astype(np.uint8)
    n, lab = cv2.connectedComponents(hot, connectivity=8)
    if n <= 1 or not (hot & inbox).any():
        return {**f, "a_iou": 0.0, "a_offset": OFFSET_CAP, "a_inside": 0.0, "a_fill": 0.0}
    counts = np.bincount(lab[inbox], minlength=n)
    counts[0] = 0
    blob = lab == counts.argmax()
    ys, xs = np.nonzero(blob)
    gx1, gy1, gx2, gy2 = xs.min() + wx1, ys.min() + wy1, xs.max() + 1 + wx1, ys.max() + 1 + wy1
    ix = max(0, min(x2, gx2) - max(x1, gx1)); iy = max(0, min(y2, gy2) - max(y1, gy1))
    inter = ix * iy
    iou = inter / (w * h + (gx2 - gx1) * (gy2 - gy1) - inter)
    off = np.hypot(xs.mean() + wx1 + 0.5 - cx, ys.mean() + wy1 + 0.5 - cy) / max(np.hypot(w, h), 1e-6)
    n_in = (blob & inbox).sum()
    f.update({"a_iou": float(iou), "a_offset": float(min(off, OFFSET_CAP)),
              "a_inside": float(n_in / blob.sum()), "a_fill": float(n_in / inbox.sum())})
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tables (quick test)")
    a = ap.parse_args()

    files = sorted(glob.glob(str(TABLES / f"det_{a.split}_*_s*.csv")))
    files = files[:a.limit] if a.limit else files
    rows = []
    for fn in files:
        df = pd.read_csv(fn)
        df = df[df["label"] != -1]                      # same rows as meta_<split>.csv
        cache = {}
        for r in df.itertuples(index=False):
            if r.image not in cache:
                gray = cv2.imread(str(image_path(a.split, r.condition, r.image)), cv2.IMREAD_GRAYSCALE).astype(np.float64)
                cache = {r.image: (gray, maps(gray))}   # rows are grouped by image
            gray, m = cache[r.image]
            rows.append({"image": r.image, "condition": r.condition, "seed": r.seed, "det_id": r.det_id,
                         "label": r.label, **box_features(gray, m, (r.x1, r.y1, r.x2, r.y2))})
        print(f"{Path(fn).name:<45} {len(df):6d} detections", flush=True)

    out = pd.DataFrame(rows)[KEYS + G1 + G2]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"qarl_plus_{a.split}{'_test_run' if a.limit else ''}.csv"
    out.to_csv(path, index=False)
    print(f"\n{len(out)} detections x {len(G1 + G2)} QARL+ features -> {path}")
    print("\nmedian per class (1 = correct, 0 = incorrect):")
    print(out.groupby("label")[G1 + G2].median().round(3).to_string())


if __name__ == "__main__":
    main()
