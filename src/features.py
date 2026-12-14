"""MetaDetect features for every detection (B4; Schubert et al., 2021; proposal Sec. 6.3).

Input : runs/tables/det_<split>_<condition>_s<seed>.csv (from match.py, needs the cand_boxes column)
Output: runs/features/meta_<split>.csv - one row per detection (ignored DontCare rows dropped)

Per detection (= kept box after NMS) we describe:
  kept box : score, x1, y1, x2, y2, area, perimeter, area/perimeter, n_cand,
             iou_pb = max IoU with any OTHER kept box in the same image
  its group: min / max / mean / std over all candidates in the group (kept box included) of
             score, IoU with the kept box, x1, y1, x2, y2, area, perimeter, area/perimeter
MetaDetect's dropout-based features are not used (non-dropout detector, as in the proposal).

Usage:
  py src/features.py
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from paths import PRECISIONS, run_dirs

TABLES = Path("runs/tables")
OUT = Path("runs/features")
KEYS = ["image", "condition", "seed", "det_id", "label"]


def geometry(b):
    """b: [N,4] xyxy -> dict of per-box arrays."""
    w = np.clip(b[:, 2] - b[:, 0], 0, None)
    h = np.clip(b[:, 3] - b[:, 1], 0, None)
    area, perim = w * h, 2 * (w + h)
    return {"x1": b[:, 0], "y1": b[:, 1], "x2": b[:, 2], "y2": b[:, 3],
            "area": area, "perim": perim, "ratio": area / np.maximum(perim, 1e-9)}


def iou_matrix(b):
    x1 = np.maximum(b[:, None, 0], b[None, :, 0]); y1 = np.maximum(b[:, None, 1], b[None, :, 1])
    x2 = np.minimum(b[:, None, 2], b[None, :, 2]); y2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(a[:, None] + a[None, :] - inter, 1e-9)


def features_for_table(df):
    rows = []
    for _, img in df.groupby("image", sort=False):
        kept = img[["x1", "y1", "x2", "y2"]].to_numpy(float)
        iou = iou_matrix(kept)
        np.fill_diagonal(iou, 0)
        iou_pb = iou.max(axis=1) if len(kept) > 1 else np.zeros(len(kept))
        for k, (_, r) in enumerate(img.iterrows()):
            f = {key: r[key] for key in KEYS}
            g = geometry(kept[k:k + 1])
            f.update({"score": r["score"], **{f"k_{n}": v[0] for n, v in g.items()},
                      "n_cand": r["n_cand"], "iou_pb": iou_pb[k]})
            cand = {"score": np.array(json.loads(r["cand_scores"])),
                    "iou": np.array(json.loads(r["cand_ious"])),
                    **geometry(np.array(json.loads(r["cand_boxes"]), dtype=float).reshape(-1, 4))}
            for n, v in cand.items():
                f[f"c_{n}_min"], f[f"c_{n}_max"] = v.min(), v.max()
                f[f"c_{n}_mean"], f[f"c_{n}_std"] = v.mean(), v.std()
            rows.append(f)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--run", "--precision", dest="precision", default="fp32", choices=PRECISIONS,
                    help="fp32 = main analysis; int8 = Pi INT8 detections (E4); e8_* = sensitivity runs (E8)")
    a = ap.parse_args()
    global TABLES, OUT
    TABLES = run_dirs(a.precision)["tables"]
    OUT = run_dirs(a.precision)["features"]

    files = sorted(glob.glob(str(TABLES / f"det_{a.split}_*_s*.csv")))
    rows = []
    for fn in files:
        df = pd.read_csv(fn)
        assert "cand_boxes" in df.columns, f"{fn} has no cand_boxes - rebuild with: py src/match.py --all --overwrite"
        df = df[df["label"] != -1]                     # DontCare-ignored detections are not scored
        rows += features_for_table(df)
        print(f"{Path(fn).name:<45} {len(df):6d} detections")

    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"meta_{a.split}.csv"
    out.to_csv(path, index=False)
    feats = [c for c in out.columns if c not in KEYS]
    print(f"\n{len(out)} detections x {len(feats)} features "
          f"(correct {int((out.label == 1).sum())}, incorrect {int((out.label == 0).sum())}) -> {path}")


if __name__ == "__main__":
    main()
