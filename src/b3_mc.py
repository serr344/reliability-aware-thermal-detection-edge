"""B3 MC Dropout inference, matching and MC features (proposal Sec. 4, B3 secondary).

For every image: T stochastic forward passes of the dropout detector (src/b3_train.py) with dropout on
(BatchNorm stays in eval mode), done as one batch of T copies of the letterboxed image. YOLOv8 predicts on
a fixed grid, so pass t and pass t' give a prediction for the same ~10.5k anchors: scores and boxes are
averaged per anchor across the T passes. The mean predictions then go through the same pipeline as the
main detector: confidence 0.25, greedy NMS IoU 0.70 (torchvision, same kept set as detections.greedy_nms),
one-to-one matching at IoU 0.5 with the DontCare rule (match.match).

MC features of each kept box (from its anchor's T passes):
  mc_mean   mean score (= the detection score)
  mc_std    std of the score
  mc_sx1, mc_sy1, mc_sx2, mc_sy2   std of each box coordinate / box width (x) or height (y)

Usage:
  py src/b3_mc.py --split val --seed 42            # 16 conditions (skips finished tables)
  py src/b3_mc.py --split test --seed 42
Output: runs/b3/tables/det_<split>_<condition>_s<seed>.csv, img_..., summary_<split>_s<seed>.csv
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

from detections import NMS_IOU
from match import CONDITIONS, CONF, image_path, load_gt, match

OUT = Path("runs/b3/tables")
T_PASSES, P_DROP = 10, 0.1
IMGSZ = 800


def weights(seed, p=P_DROP):
    return Path(f"runs/detect/yolov8n_mcdrop{p}_SGD_img{IMGSZ}_b8_lr0.01_s{seed}/weights/best.pt")


def load_mc_net(path):
    net = YOLO(path).model.to("cuda" if torch.cuda.is_available() else "cpu").float().eval()
    drops = [m for m in net.modules() if isinstance(m, nn.Dropout)]
    assert len(drops) == 6, f"{path}: expected 6 dropout layers, found {len(drops)}"
    for m in drops:
        m.train()                                   # MC Dropout: dropout on, BatchNorm in eval mode
    return net


def mc_candidates(net, img0, T):
    """Per-anchor mean / std over T passes, in original image pixels."""
    stride = int(net.stride.max())
    device = next(net.parameters()).device
    img = LetterBox((IMGSZ, IMGSZ), auto=True, stride=stride)(image=img0)
    x = torch.from_numpy(img[..., ::-1].transpose(2, 0, 1).copy()).float().div(255)[None].to(device)
    with torch.no_grad():
        out = net(x.expand(T, -1, -1, -1).contiguous())
    raw = (out[0] if isinstance(out, (list, tuple)) else out).transpose(1, 2)   # [T, N, 5]
    boxes = torch.stack([ops.scale_boxes(x.shape[2:], ops.xywh2xyxy(r[:, :4]).clone(), img0.shape[:2])
                         for r in raw])                                        # [T, N, 4]
    s = raw[..., 4]
    return boxes.mean(0), s.mean(0), boxes.std(0), s.std(0)


def out_paths(split, condition, seed):
    tag = condition.replace("/", "_")
    return OUT / f"det_{split}_{tag}_s{seed}.csv", OUT / f"img_{split}_{tag}_s{seed}.csv"


def run(net, gt, split, condition, seed, T):
    det_csv, img_csv = out_paths(split, condition, seed)
    torch.manual_seed(seed * 100 + CONDITIONS.index(condition))     # reproducible dropout masks
    times = []
    with open(det_csv, "w", newline="") as fd, open(img_csv, "w", newline="") as fi:
        wd, wi = csv.writer(fd), csv.writer(fi)
        wd.writerow(["image", "condition", "seed", "det_id", "score", "x1", "y1", "x2", "y2", "label",
                     "match_iou", "mc_mean", "mc_std", "mc_sx1", "mc_sy1", "mc_sx2", "mc_sy2"])
        wi.writerow(["image", "condition", "seed", "n_persons", "n_det", "n_correct", "n_missed"])
        for fname in sorted(gt):
            persons, dontcare = gt[fname]
            img = cv2.imread(str(image_path(split, condition, fname)))
            assert img is not None, f"missing image for {fname}"
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            b, s, bsd, ssd = mc_candidates(net, img, T)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            b, s, bsd, ssd = b.cpu(), s.cpu(), bsd.cpu(), ssd.cpu()
            idx = torch.nonzero(s >= CONF).flatten()
            idx = idx[nms(b[idx], s[idx], NMS_IOU)]                      # kept, descending score
            kept = [{"box": b[i].tolist(), "score": s[i].item()} for i in idx]
            labels, ious, missed = match(kept, persons, dontcare)
            for j, (i, k, lab, iou) in enumerate(zip(idx.tolist(), kept, labels, ious)):
                x1, y1, x2, y2 = k["box"]
                w, h = max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)
                sd = bsd[i].tolist()
                wd.writerow([fname, condition, seed, j, f"{k['score']:.5f}", *[f"{v:.2f}" for v in k["box"]],
                             lab, f"{iou:.4f}", f"{k['score']:.5f}", f"{ssd[i].item():.5f}",
                             f"{sd[0] / w:.5f}", f"{sd[1] / h:.5f}", f"{sd[2] / w:.5f}", f"{sd[3] / h:.5f}"])
            wi.writerow([fname, condition, seed, len(persons), len(kept), labels.count(1), missed])
    return float(np.median(times[5:] if len(times) > 10 else times))


def summarize(split, condition, seed):
    det_csv, img_csv = out_paths(split, condition, seed)
    labels = [r["label"] for r in csv.DictReader(open(det_csv))]
    imgs = list(csv.DictReader(open(img_csv)))
    persons = sum(int(r["n_persons"]) for r in imgs)
    missed = sum(int(r["n_missed"]) for r in imgs)
    tp, fp, ign = labels.count("1"), labels.count("0"), labels.count("-1")
    assert tp + missed == persons, f"check failed for {condition} s{seed}"
    return {"split": split, "condition": condition, "seed": seed, "persons": persons,
            "detections": tp + fp + ign, "correct": tp, "incorrect": fp, "ignored": ign, "missed": missed,
            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(persons, 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--T", type=int, default=T_PASSES, help="number of stochastic passes")
    ap.add_argument("--p", type=float, default=P_DROP, help="dropout probability of the trained detector")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load_gt(a.split)
    net = None
    rows = []
    for cond in a.conditions:
        t = None
        if a.overwrite or not all(p.exists() for p in out_paths(a.split, cond, a.seed)):
            net = net or load_mc_net(weights(a.seed, a.p))
            t = run(net, gt, a.split, cond, a.seed, a.T)
        s = summarize(a.split, cond, a.seed)
        s["mc_forward_ms"] = round(t * 1000, 1) if t is not None else ""
        rows.append(s)
        print(f"s{a.seed:<5} {cond:<24} det {s['detections']:5d}  correct {s['correct']:5d}  "
              f"incorrect {s['incorrect']:4d}  missed {s['missed']:5d}  P {s['precision']:.3f}  "
              f"R {s['recall']:.3f}" + (f"  {a.T} passes {t * 1000:.0f} ms/img" if t is not None else ""), flush=True)
    out = OUT / f"summary_{a.split}_s{a.seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
