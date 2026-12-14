"""Match detections to ground truth and build the per-detection table (Sec. 6.3-6.4).

For one split, condition and seed:
  1. raw candidates + external greedy NMS (conf 0.25, IoU 0.70) from detections.py
  2. one-to-one matching by descending score at IoU >= 0.5:
       correct (1)   : best still-unmatched Person box with IoU >= 0.5
       incorrect (0) : duplicate of an already matched person, or no person at all
       ignored (-1)  : unmatched box lying mostly inside a DontCare region
  3. one row per detection (+ its candidate group), and missed persons per image

Assumption: "overlaps DontCare" = at least 50 % of the detection's area inside a DontCare box.

Usage:
  py src/match.py                                   # clean val, seed 42
  py src/match.py --condition gaussian_noise/severe --seed 123
  py src/match.py --all                             # 16 conditions x 3 seeds + summary table
  py src/match.py --all --overwrite                 # rebuild all tables
  py src/match.py --all --conf 0.01 --run e8_conf001   # E8: detections at confidence 0.01
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from detections import NMS_IOU, greedy_nms, raw_candidates
from paths import PRECISIONS, run_dirs

RAW = Path("data/raw/hit-uav/normal_json")
CLEAN = Path("data/processed/hit-uav-person/images")
CORRUPT = Path("data/corrupted")
OUT = Path("runs/tables")
WEIGHTS = {
    42: "runs/detect/yolov8n_hp_SGD_img800_b8_lr0.01_s42/weights/best.pt",
    123: "runs/detect/yolov8n_final_SGD_img800_b8_lr0.01_s123/weights/best.pt",
    2026: "runs/detect/yolov8n_final_SGD_img800_b8_lr0.01_s2026/weights/best.pt",
}
PERSON, DONTCARE = 0, 4
CONF, MATCH_IOU, DONTCARE_IOA = 0.25, 0.5, 0.5


def load_gt(split):
    """filename -> (person boxes [P,4], dontcare boxes [D,4]) in xyxy pixels."""
    d = json.load(open(RAW / "annotations" / f"{split}.json"))
    id2name = {im["id"]: im["filename"] for im in d["images"]}
    gt = {name: ([], []) for name in id2name.values()}
    for a in d["annotation"]:
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        if a["category_id"] == PERSON:
            gt[id2name[a["image_id"]]][0].append([x, y, x + w, y + h])
        elif a["category_id"] == DONTCARE:
            gt[id2name[a["image_id"]]][1].append([x, y, x + w, y + h])
    t = lambda b: torch.tensor(b, dtype=torch.float32).reshape(-1, 4)
    return {k: (t(p), t(dc)) for k, (p, dc) in gt.items()}


def ioa(det, regions):
    """Fraction of det's area inside each region. det [4], regions [R,4] -> [R]."""
    x1 = torch.maximum(det[0], regions[:, 0]); y1 = torch.maximum(det[1], regions[:, 1])
    x2 = torch.minimum(det[2], regions[:, 2]); y2 = torch.minimum(det[3], regions[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area = (det[2] - det[0]) * (det[3] - det[1])
    return inter / area.clamp(min=1e-9)


def match(kept, persons, dontcare, match_iou=None):
    """kept is sorted by score (highest first). Returns labels, matched IoUs, number of missed persons."""
    thr = MATCH_IOU if match_iou is None else match_iou
    labels, ious = [], []
    used = torch.zeros(len(persons), dtype=torch.bool)
    for k in kept:
        det = torch.tensor(k["box"])
        iou = box_iou(det[None], persons)[0] if len(persons) else torch.zeros(0)
        free = iou.clone()
        free[used] = -1                                  # already matched persons cannot be reused
        if len(persons) and free.max() >= thr:
            j = int(free.argmax())
            used[j] = True
            labels.append(1); ious.append(float(iou[j]))
        elif len(persons) and iou.max() >= thr:   # only overlaps an already matched person
            labels.append(0); ious.append(float(iou.max()))
        elif len(dontcare) and ioa(det, dontcare).max() >= DONTCARE_IOA:
            labels.append(-1); ious.append(0.0)
        else:
            labels.append(0); ious.append(float(iou.max()) if len(persons) else 0.0)
    return labels, ious, int((~used).sum())


def image_path(split, condition, fname):
    if condition == "clean":
        return CLEAN / split / fname
    return CORRUPT / condition / "images" / split / (Path(fname).stem + ".png")


CONDITIONS = ["clean"] + [f"{c}/{l}" for c in ["gaussian_noise", "motion_blur", "low_contrast",
                                                 "low_resolution", "impulse_noise"]
                           for l in ["mild", "moderate", "severe"]]


def load_net(seed):
    return YOLO(WEIGHTS[seed]).model.to("cuda" if torch.cuda.is_available() else "cpu").float().eval()


def out_paths(split, condition, seed):
    tag = condition.replace("/", "_")
    return OUT / f"det_{split}_{tag}_s{seed}.csv", OUT / f"img_{split}_{tag}_s{seed}.csv"


def run(net, gt, split, condition, seed):
    """Write the detection and image tables for one split / condition / seed."""
    OUT.mkdir(parents=True, exist_ok=True)
    det_csv, img_csv = out_paths(split, condition, seed)
    with open(det_csv, "w", newline="") as fd, open(img_csv, "w", newline="") as fi:
        wd, wi = csv.writer(fd), csv.writer(fi)
        wd.writerow(["image", "condition", "seed", "det_id", "score", "x1", "y1", "x2", "y2",
                     "label", "match_iou", "n_cand", "cand_scores", "cand_ious", "cand_boxes"])
        wi.writerow(["image", "condition", "seed", "n_persons", "n_det", "n_correct", "n_missed"])
        for fname in sorted(gt):
            persons, dontcare = gt[fname]
            img = cv2.imread(str(image_path(split, condition, fname)))
            assert img is not None, f"missing image for {fname}"
            boxes, scores = raw_candidates(net, img)
            kept = greedy_nms(boxes.cpu(), scores.cpu(), conf=CONF, iou_thr=NMS_IOU)
            labels, ious, missed = match(kept, persons, dontcare)
            for i, (k, lab, iou) in enumerate(zip(kept, labels, ious)):
                wd.writerow([fname, condition, seed, i, f"{k['score']:.5f}",
                             *[f"{v:.2f}" for v in k["box"]], lab, f"{iou:.4f}", len(k["cand_scores"]),
                             json.dumps([round(s, 5) for s in k["cand_scores"]]),
                             json.dumps([round(v, 4) for v in k["cand_ious"]]),
                             json.dumps([[round(c, 1) for c in b] for b in k["cand_boxes"]])])
            wi.writerow([fname, condition, seed, len(persons), len(kept), labels.count(1), missed])


def summarize(split, condition, seed):
    """Counts and operating-point P/R read back from the written tables."""
    det_csv, img_csv = out_paths(split, condition, seed)
    labels = [r["label"] for r in csv.DictReader(open(det_csv))]
    imgs = list(csv.DictReader(open(img_csv)))
    persons = sum(int(r["n_persons"]) for r in imgs)
    missed = sum(int(r["n_missed"]) for r in imgs)
    tp, fp, ign = labels.count("1"), labels.count("0"), labels.count("-1")
    assert tp + missed == persons, f"check failed for {condition} s{seed}"
    return {"split": split, "condition": condition, "seed": seed, "persons": persons,
            "detections": tp + fp + ign, "correct": tp, "incorrect": fp, "ignored": ign,
            "missed": missed, "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(persons, 1), 4)}


def main():
    global OUT, CONF, MATCH_IOU
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--condition", default="clean", help="clean or <corruption>/<level>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all", action="store_true", help="all 16 conditions x 3 seeds (skips finished tables)")
    ap.add_argument("--overwrite", action="store_true", help="with --all: rebuild tables that already exist")
    ap.add_argument("--conf", type=float, default=CONF, help="detection confidence (main 0.25; E8 0.01)")
    ap.add_argument("--match-iou", type=float, default=MATCH_IOU, help="matching IoU (main 0.5; E8 0.3)")
    ap.add_argument("--run", default="fp32", choices=PRECISIONS, help="output folder (paths.run_dirs)")
    a = ap.parse_args()
    CONF, MATCH_IOU, OUT = a.conf, a.match_iou, run_dirs(a.run)["tables"]
    if a.run == "fp32":
        assert (CONF, MATCH_IOU) == (0.25, 0.5), "non-default settings must not overwrite the main tables: use --run"
    gt = load_gt(a.split)

    if not a.all:
        run(load_net(a.seed), gt, a.split, a.condition, a.seed)
        s = summarize(a.split, a.condition, a.seed)
        print(f"{a.split} | {a.condition} | seed {a.seed} | conf {CONF}, match IoU {MATCH_IOU}")
        print(f"images {len(gt)}, persons {s['persons']}")
        print(f"detections {s['detections']}: correct {s['correct']}, incorrect {s['incorrect']}, "
              f"ignored (DontCare) {s['ignored']}")
        print(f"missed persons {s['missed']}  (check passed: correct + missed = persons)")
        print(f"precision {s['precision']:.3f}, recall {s['recall']:.3f}")
        print("-> " + "\n-> ".join(str(p) for p in out_paths(a.split, a.condition, a.seed)))
        return

    rows = []
    for seed in WEIGHTS:
        net = None
        for cond in CONDITIONS:
            if a.overwrite or not all(p.exists() for p in out_paths(a.split, cond, seed)):
                net = net or load_net(seed)
                run(net, gt, a.split, cond, seed)
            s = summarize(a.split, cond, seed)
            rows.append(s)
            print(f"s{seed:<5} {cond:<24} det {s['detections']:5d}  correct {s['correct']:5d}  "
                  f"incorrect {s['incorrect']:4d}  missed {s['missed']:5d}  "
                  f"P {s['precision']:.3f}  R {s['recall']:.3f}", flush=True)
    out = OUT / f"summary_{a.split}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
