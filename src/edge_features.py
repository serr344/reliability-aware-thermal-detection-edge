"""Reliability features without pandas, for the Raspberry Pi (E6) - NumPy + OpenCV only.

Same definitions as the laptop code, computed directly from the output of edge_infer.greedy_nms:
  meta_features()    : the 46 MetaDetect features of src/features.py (B4)
  quality_features() : g_blur, g_noise, g_contrast and l_diff, l_absdiff of src/quality.py (QARL extra)
Column order = the order used to fit the reliability models (reliability.py: meta + GLOBAL + LOCAL).
Checked against runs/features/*.csv with src/check_edge_features.py.
"""
import cv2
import numpy as np

GEOM = ["x1", "y1", "x2", "y2", "area", "perim", "ratio"]
CAND = ["score", "iou"] + GEOM
META_NAMES = (["score"] + [f"k_{n}" for n in GEOM] + ["n_cand", "iou_pb"]
              + [f"c_{n}_{s}" for n in CAND for s in ["min", "max", "mean", "std"]])
GLOBAL = ["g_blur", "g_noise", "g_contrast"]
LOCAL = ["l_diff", "l_absdiff"]
RING = 1.5


def geometry(b):
    """b: [N,4] xyxy -> [N,7] x1, y1, x2, y2, area, perimeter, area/perimeter."""
    w = np.clip(b[:, 2] - b[:, 0], 0, None)
    h = np.clip(b[:, 3] - b[:, 1], 0, None)
    area, perim = w * h, 2 * (w + h)
    return np.stack([b[:, 0], b[:, 1], b[:, 2], b[:, 3], area, perim, area / np.maximum(perim, 1e-9)], 1)


def iou_matrix(b):
    x1 = np.maximum(b[:, None, 0], b[None, :, 0]); y1 = np.maximum(b[:, None, 1], b[None, :, 1])
    x2 = np.minimum(b[:, None, 2], b[None, :, 2]); y2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(a[:, None] + a[None, :] - inter, 1e-9)


def meta_features(kept):
    """kept: list of dicts from greedy_nms (one image). Returns [N, 46] float64."""
    if not kept:
        return np.zeros((0, len(META_NAMES)))
    boxes = np.array([k["box"] for k in kept], dtype=float)
    iou = iou_matrix(boxes)
    np.fill_diagonal(iou, 0)
    iou_pb = iou.max(axis=1) if len(kept) > 1 else np.zeros(len(kept))
    kg = geometry(boxes)
    out = np.empty((len(kept), len(META_NAMES)))
    for i, k in enumerate(kept):
        cb = np.asarray(k["cand_boxes"], dtype=float).reshape(-1, 4)
        c = np.column_stack([np.asarray(k["cand_scores"], float), np.asarray(k["cand_ious"], float), geometry(cb)])
        stats = np.stack([c.min(0), c.max(0), c.mean(0), c.std(0)], 1).ravel()   # per feature: min, max, mean, std
        out[i] = np.concatenate([[k["score"]], kg[i], [len(k["cand_scores"]), iou_pb[i]], stats])
    return out


def global_quality(gray):
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    resid = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float64)
    return np.array([lap.var(), resid.std(), gray.std()])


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
    ring_n = outer.size - inner.size
    ring_mean = (outer.sum() - inner.sum()) / ring_n if ring_n > 0 else inner.mean()
    d = inner.mean() - ring_mean
    return d, abs(d)


def quality_features(img_bgr, kept):
    """Global quality (same for all boxes) + local ring contrast. Returns [N, 5] float64."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g = global_quality(gray)
    out = np.empty((len(kept), 5))
    for i, k in enumerate(kept):
        out[i, :3] = g
        out[i, 3:] = local_contrast(gray, k["box"])
    return out
