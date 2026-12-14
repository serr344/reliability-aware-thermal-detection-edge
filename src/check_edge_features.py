"""Check that src/edge_features.py (NumPy, for the Pi) reproduces the laptop features exactly.

For a few detection tables, the kept boxes and candidate groups are read back from the CSV, the features are
recomputed with edge_features (image read in colour, as on the Pi), and compared with
runs/<precision>/features/meta_<split>.csv and quality_<split>.csv.

Usage: py src/check_edge_features.py
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

from edge_features import GLOBAL, LOCAL, META_NAMES, meta_features, quality_features
from pi_detect import image_path                      # val paths, no torch needed
from paths import PRECISIONS, run_dirs

KEYS = ["image", "condition", "seed", "det_id"]
TABLES = ["clean_s42", "impulse_noise_severe_s42", "motion_blur_moderate_s123", "low_contrast_severe_s2026"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--precision", default="fp32", choices=PRECISIONS)
    a = ap.parse_args()
    d = run_dirs(a.precision)
    meta = pd.read_csv(d["features"] / f"meta_{a.split}.csv").set_index(KEYS)
    qual = pd.read_csv(d["features"] / f"quality_{a.split}.csv").set_index(KEYS)
    worst_m, worst_q, n = 0.0, 0.0, 0
    for t in TABLES:
        df = pd.read_csv(d["tables"] / f"det_{a.split}_{t}.csv")
        for img_name, img in df.groupby("image", sort=False):
            kept = [{"box": [r.x1, r.y1, r.x2, r.y2], "score": r.score,
                     "cand_scores": json.loads(r.cand_scores), "cand_ious": json.loads(r.cand_ious),
                     "cand_boxes": json.loads(r.cand_boxes)} for r in img.itertuples()]
            fm = meta_features(kept)
            bgr = cv2.imread(str(image_path(img["condition"].iloc[0], img_name)))
            fq = quality_features(bgr, kept)
            keep = (img["label"] != -1).to_numpy()            # laptop tables drop DontCare-ignored rows
            idx = [tuple(k) for k in img.loc[keep, KEYS].itertuples(index=False)]
            ref_m = meta.loc[idx, META_NAMES].to_numpy(float)
            ref_q = qual.loc[idx, GLOBAL + LOCAL].to_numpy(float)
            worst_m = max(worst_m, np.max(np.abs(fm[keep] - ref_m) / np.maximum(np.abs(ref_m), 1)) if keep.any() else 0)
            worst_q = max(worst_q, np.max(np.abs(fq[keep] - ref_q) / np.maximum(np.abs(ref_q), 1)) if keep.any() else 0)
            n += int(keep.sum())
        print(f"{t:<32} checked")
    print(f"\n{n} detections; max relative difference: MetaDetect {worst_m:.2e}, quality {worst_q:.2e}")
    print("OK" if max(worst_m, worst_q) < 1e-6 else "MISMATCH - check before benchmarking")


if __name__ == "__main__":
    main()
