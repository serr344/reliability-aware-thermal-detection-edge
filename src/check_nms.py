"""Check our raw output + external NMS against Ultralytics predict() on a whole split (Round 1 feedback item 7).

For every image: same number of kept boxes? Boxes are paired by IoU (>= 0.9); for pairs we report the
max |score difference| and max box-coordinate difference (px); unpaired boxes are listed with their score.

Usage:
  py src/check_nms.py                                  # seed 42, clean + 3 corrupted conditions, val
  py src/check_nms.py --seed 123 --conditions clean
"""
import argparse

import cv2
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from detections import NMS_IOU, greedy_nms, raw_candidates
from match import CONF, WEIGHTS, image_path, load_gt


def pair_up(o_b, o_s, r_b, r_s):
    """Pair our boxes with Ultralytics boxes by IoU (not by score order, which swaps for near-equal scores).
    Returns max |d score|, max |d box| over pairs, and the scores of boxes without a partner (IoU < 0.9)."""
    d_s = d_b = 0.0
    unpaired = []
    used = torch.zeros(len(r_b), dtype=torch.bool)
    iou = box_iou(o_b, r_b) if len(o_b) and len(r_b) else torch.zeros(len(o_b), len(r_b))
    for i in range(len(o_b)):
        cand = iou[i].clone(); cand[used] = -1
        j = int(cand.argmax()) if len(r_b) else -1
        if j < 0 or cand[j] < 0.9:
            unpaired.append(("ours", float(o_s[i]))); continue
        used[j] = True
        d_s = max(d_s, abs(float(o_s[i] - r_s[j])))
        d_b = max(d_b, float((o_b[i] - r_b[j]).abs().max()))
    unpaired += [("ultra", float(r_s[j])) for j in range(len(r_b)) if not used[j]]
    return d_s, d_b, unpaired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conditions", nargs="+",
                    default=["clean", "gaussian_noise/severe", "motion_blur/moderate", "impulse_noise/severe"])
    a = ap.parse_args()

    yolo = YOLO(WEIGHTS[a.seed])
    net = yolo.model.to("cuda" if torch.cuda.is_available() else "cpu").float().eval()
    names = sorted(load_gt(a.split))

    print(f"{'condition':<24} {'images':>6} {'same count':>10} {'ours':>6} {'ultra':>6} "
          f"{'paired':>6} {'max |d score|':>13} {'max |d box| px':>14}")
    notes = []
    for cond in a.conditions:
        same = n_ours = n_ref = n_pair = 0
        d_score = d_box = 0.0
        for fname in names:
            path = str(image_path(a.split, cond, fname))
            boxes, scores = raw_candidates(net, cv2.imread(path))
            ours = greedy_nms(boxes.cpu(), scores.cpu(), conf=CONF, iou_thr=NMS_IOU)
            ref = yolo.predict(path, imgsz=800, conf=CONF, iou=NMS_IOU, verbose=False)[0].boxes
            n_ours += len(ours); n_ref += len(ref); same += len(ours) == len(ref)
            o_s = torch.tensor([k["score"] for k in ours]); o_b = torch.tensor([k["box"] for k in ours]).reshape(-1, 4)
            ds, db, unp = pair_up(o_b, o_s, ref.xyxy.cpu(), ref.conf.cpu())
            n_pair += len(ours) - sum(u[0] == "ours" for u in unp)
            d_score, d_box = max(d_score, ds), max(d_box, db)
            notes += [f"  {cond:<24} {fname}: only in {who}, score {sc:.4f}" for who, sc in unp]
        print(f"{cond:<24} {len(names):6d} {same:10d} {n_ours:6d} {n_ref:6d} {n_pair:6d} "
              f"{d_score:13.5f} {d_box:14.3f}")
    print(f"\nboxes without a partner (IoU >= 0.9): {len(notes)}")
    print("\n".join(notes[:30]))


if __name__ == "__main__":
    main()
