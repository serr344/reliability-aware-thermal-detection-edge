"""Check our external NMS against Ultralytics' own NMS on the same INT8 raw outputs (Round 1 feedback item 7).

The INT8 ONNX model runs once per image. The same raw output [1, 5, N] then goes through
  ours  : edge_infer.scale_boxes + greedy_nms (NumPy, the code used on the Raspberry Pi)
  ultra : ultralytics non_max_suppression + scale_boxes (the steps of Ultralytics predict())
so any difference comes from the NMS code, not from the model. Kept boxes are paired by IoU >= 0.9, as in
check_nms.py. INT8 scores take few distinct values, so many overlapping candidates have exactly the same score,
and which one is kept depends only on the sort order. Two runs separate this effect:
  as is       : the raw output unchanged (unpaired boxes with an equal-score overlapping candidate: "tie")
  ties broken : equal scores are first made distinct by a tiny shift (1e-6 per rank), the same for both NMS

Note: this runs on the laptop (x86). The INT8 model gives other raw outputs on ARM, so the boxes are not
those of E4; the comparison concerns the NMS step only.

Usage:
  py src/check_nms_int8.py                               # seed 42, clean + 3 corrupted conditions, val
  py src/check_nms_int8.py --seed 123 --conditions clean
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression

from edge_infer import NMS_IOU, OnnxDetector, box_iou, greedy_nms, letterbox, pair_kept, scale_boxes, to_input
from pi_detect import CLEAN, CONF, image_path


def ultra_nms(raw, in_shape, orig_shape):
    """Ultralytics NMS on the raw output, boxes in original image pixels. Returns a list like greedy_nms()."""
    det = non_max_suppression(torch.from_numpy(raw.copy()), conf_thres=CONF, iou_thres=NMS_IOU, nc=1)[0]
    det[:, :4] = ops.scale_boxes(in_shape, det[:, :4], orig_shape)
    return [{"box": d[:4], "score": d[4]} for d in det.tolist()]


def is_tie(k, boxes, scores):
    """True if another candidate has the same score as k and overlaps it above the NMS threshold."""
    same = np.abs(scores - k["score"]) < 1e-6
    return int((box_iou(np.array(k["box"]), boxes[same]) > NMS_IOU).sum()) > 1      # > 1: k itself is included


def break_ties(raw):
    """Copy of raw where the scores >= CONF are strictly decreasing in rank (shift 1e-6 per rank)."""
    raw = raw.copy()
    s = raw[0, 4]
    order = np.argsort(-s, kind="stable")[:int((s >= CONF).sum())]
    s[order] -= np.arange(len(order), dtype=np.float32) * 1e-6
    return raw


def compare(raw, in_shape, orig_shape, r):
    """Run both NMS on one raw output, add the counts to r, return the unpaired boxes."""
    p = raw[0].T
    xy, wh = p[:, :2], p[:, 2:4]
    boxes = scale_boxes(in_shape, np.concatenate([xy - wh / 2, xy + wh / 2], 1), orig_shape)
    ours, ultra = greedy_nms(boxes, p[:, 4], conf=CONF), ultra_nms(raw, in_shape, orig_shape)
    pairs = pair_kept(ours, ultra)
    r["ours"] += len(ours); r["ultra"] += len(ultra); r["paired"] += len(pairs)
    r["paired_iou50"] += len(pair_kept(ours, ultra, 0.5))
    r["same_count"] += len(ours) == len(ultra)
    for i, j in pairs:
        r["max_dscore"] = max(r["max_dscore"], abs(ours[i]["score"] - ultra[j]["score"]))
        r["max_dbox"] = max(r["max_dbox"], float(np.abs(np.subtract(ours[i]["box"], ultra[j]["box"])).max()))
    unpaired = []
    for who, kept, used in [("ours", ours, {i for i, _ in pairs}), ("ultra", ultra, {j for _, j in pairs})]:
        for i, k in enumerate(kept):
            if i not in used:
                tie = int(is_tie(k, boxes, p[:, 4]))
                r["unpaired"] += 1; r["unpaired_tie"] += tie
                unpaired.append([who, f"{k['score']:.5f}", *[f"{v:.1f}" for v in k["box"]], tie])
    return unpaired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conditions", nargs="+",
                    default=["clean", "gaussian_noise/severe", "motion_blur/moderate", "impulse_noise/severe"])
    ap.add_argument("--out", default="results/int8/nms_check")
    a = ap.parse_args()

    det = OnnxDetector(f"weights/edge/yolov8n_s{a.seed}_int8.onnx")
    names = sorted(p.name for p in CLEAN.glob("*.jpg"))
    assert names, f"no images in {CLEAN}"

    print(f"{'condition':<22} {'scores':<12} {'images':>6} {'same count':>10} {'ours':>6} {'ultra':>6} {'paired':>6} "
          f"{'IoU>=.5':>7} {'max |d score|':>13} {'max |d box|':>11} {'unpaired':>8} {'tie':>5}")
    rows, notes, t0 = [], [], time.time()
    for cond in a.conditions:
        res = {m: dict(condition=cond, seed=a.seed, scores=m, images=len(names), same_count=0, ours=0, ultra=0,
                       paired=0, paired_iou50=0, max_dscore=0.0, max_dbox=0.0, unpaired=0, unpaired_tie=0)
               for m in ("as is", "ties broken")}
        for n in names:
            img0 = cv2.imread(str(image_path(cond, n)))
            img = letterbox(img0)
            raw = det.sess.run(None, {det.name: to_input(img)})[0]
            for m, x in (("as is", raw), ("ties broken", break_ties(raw))):
                notes += [[cond, n, m, *u] for u in compare(x, img.shape[:2], img0.shape[:2], res[m])]
        for m, r in res.items():
            rows.append(r)
            print(f"{cond:<22} {m:<12} {r['images']:6d} {r['same_count']:10d} {r['ours']:6d} {r['ultra']:6d} "
                  f"{r['paired']:6d} {r['paired_iou50']:7d} {r['max_dscore']:13.6f} {r['max_dbox']:11.4f} "
                  f"{r['unpaired']:8d} {r['unpaired_tie']:5d}", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"summary_s{a.seed}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    with open(out / f"unpaired_s{a.seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "image", "scores", "only_in", "score", "x1", "y1", "x2", "y2", "tie"])
        w.writerows(notes)
    print()
    for m in ("as is", "ties broken"):
        s = {k: sum(r[k] for r in rows if r["scores"] == m) for k in ("ours", "paired", "paired_iou50")}
        print(f"{m:<12}: {s['paired']} of {s['ours']} of our boxes paired at IoU >= 0.9 "
              f"({100 * s['paired'] / max(s['ours'], 1):.2f} %), {s['paired_iou50']} at IoU >= 0.5")
    print(f"{time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
