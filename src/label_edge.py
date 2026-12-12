"""E4: label the INT8 detections produced on the Raspberry Pi (src/pi_detect.py) on the laptop.

Uses the SAME matching as the FP32 tables (match.match: one-to-one by descending score, IoU >= 0.5,
DontCare rule), so FP32 and INT8 labels follow identical rules. Writes the same table format as
match.py, so features.py / quality.py / reliability.py ... can run on INT8 with --precision int8.

Input : runs/int8/pi_out/raw_val_<condition>_s<seed>.csv   (copied from the Pi)
Output: runs/int8/tables/det_val_*.csv, img_val_*.csv, summary_val.csv
        + side-by-side FP32 vs. INT8 detection summary (FP32 from runs/tables/summary_val.csv)
Usage : py src/label_edge.py
"""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import torch

from match import CONDITIONS, WEIGHTS, load_gt, match
from paths import run_dirs

PI_OUT = Path("runs/int8/pi_out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    gt = load_gt(a.split)
    out_dir = run_dirs("int8")["tables"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in WEIGHTS:
        for cond in CONDITIONS:
            tag = cond.replace("/", "_")
            raw = pd.read_csv(PI_OUT / f"raw_{a.split}_{tag}_s{seed}.csv", dtype={"score": str})
            by_img = {k: g for k, g in raw.groupby("image", sort=False)}
            tp = fp = ign = missed = persons = 0
            with open(out_dir / f"det_{a.split}_{tag}_s{seed}.csv", "w", newline="") as fd, \
                 open(out_dir / f"img_{a.split}_{tag}_s{seed}.csv", "w", newline="") as fi:
                wd, wi = csv.writer(fd), csv.writer(fi)
                wd.writerow(["image", "condition", "seed", "det_id", "score", "x1", "y1", "x2", "y2",
                             "label", "match_iou", "n_cand", "cand_scores", "cand_ious", "cand_boxes"])
                wi.writerow(["image", "condition", "seed", "n_persons", "n_det", "n_correct", "n_missed"])
                for fname in sorted(gt):
                    p, dc = gt[fname]
                    g = by_img.get(fname)
                    g = g.sort_values("det_id") if g is not None else pd.DataFrame(columns=raw.columns)
                    kept = [{"box": [float(r.x1), float(r.y1), float(r.x2), float(r.y2)]} for r in g.itertuples()]
                    labels, ious, miss = match(kept, p, dc)
                    for r, lab, iou in zip(g.itertuples(), labels, ious):
                        wd.writerow([fname, cond, seed, r.det_id, r.score, f"{r.x1:.2f}", f"{r.y1:.2f}",
                                     f"{r.x2:.2f}", f"{r.y2:.2f}", lab, f"{iou:.4f}", r.n_cand,
                                     r.cand_scores, r.cand_ious, r.cand_boxes])
                    wi.writerow([fname, cond, seed, len(p), len(kept), labels.count(1), miss])
                    tp += labels.count(1); fp += labels.count(0); ign += labels.count(-1)
                    missed += miss; persons += len(p)
            assert tp + missed == persons, f"check failed for {cond} s{seed}"
            rows.append({"split": a.split, "condition": cond, "seed": seed, "persons": persons,
                         "detections": tp + fp + ign, "correct": tp, "incorrect": fp, "ignored": ign,
                         "missed": missed, "precision": round(tp / max(tp + fp, 1), 4),
                         "recall": round(tp / max(persons, 1), 4)})
            print(f"int8 s{seed:<5} {cond:<24} det {tp + fp + ign:5d}  correct {tp:5d}  incorrect {fp:4d}  "
                  f"missed {missed:4d}", flush=True)
    s8 = pd.DataFrame(rows)
    s8.to_csv(out_dir / f"summary_{a.split}.csv", index=False)

    s32 = pd.read_csv(Path("runs/tables") / f"summary_{a.split}.csv")
    m = s32.merge(s8, on=["condition", "seed"], suffixes=("_fp32", "_int8"))
    t = m.groupby("condition")[["precision_fp32", "precision_int8", "recall_fp32", "recall_int8",
                                "missed_fp32", "missed_int8", "incorrect_fp32", "incorrect_int8"]].mean()
    t = t.loc[["clean"] + sorted(c for c in t.index if c != "clean")]
    print("\nE4 detection at the operating point (conf 0.25, IoU 0.5), mean over seeds: FP32 vs. INT8 (Pi)")
    print(t.round(3).to_string())
    cl, co = t.loc["clean"], t.drop("clean").mean()
    print(f"\nclean      : precision {cl.precision_fp32:.3f} -> {cl.precision_int8:.3f}, "
          f"recall {cl.recall_fp32:.3f} -> {cl.recall_int8:.3f}")
    print(f"15 corrupted: precision {co.precision_fp32:.3f} -> {co.precision_int8:.3f}, "
          f"recall {co.recall_fp32:.3f} -> {co.recall_int8:.3f}")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
