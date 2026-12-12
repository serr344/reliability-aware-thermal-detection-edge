"""E4, Raspberry Pi side: INT8 (or FP32) detections for val, all 16 conditions, on the Pi itself.

The smoke test (2026-12-12) showed that the same INT8 model gives different results on ARM and x86, so the
INT8 detections used for the E4 reliability models must come from the Pi. This script only runs the
detector + our greedy NMS (conf 0.25, IoU 0.70, candidate groups recorded); matching to the ground truth,
features and reliability fitting are done afterwards on the laptop (src/label_edge.py, ...).

Output, one file per seed and condition (same columns as runs/tables/det_*.csv, without label / match_iou):
  out/<precision>/raw_val_<condition>_s<seed>.csv
Finished files are skipped, so the script can be stopped and restarted.

Run inside pi_bundle/ (needs data/ from val_images.tar):
  nohup python3 pi_detect.py > pi_detect.log 2>&1 &      # all seeds, INT8, in the background
  tail -f pi_detect.log                                  # follow progress (Ctrl+C stops only the view)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from edge_infer import OnnxDetector, greedy_nms

CLEAN = Path("data/processed/hit-uav-person/images/val")
CORRUPT = Path("data/corrupted")
CONDITIONS = ["clean"] + [f"{c}/{l}" for c in ["gaussian_noise", "motion_blur", "low_contrast",
                                                 "low_resolution", "impulse_noise"]
                           for l in ["mild", "moderate", "severe"]]
CONF = 0.25


def image_path(condition, fname):
    if condition == "clean":
        return CLEAN / fname
    return CORRUPT / condition / "images" / "val" / (Path(fname).stem + ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    ap.add_argument("--precision", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    names = sorted(p.name for p in CLEAN.glob("*.jpg"))
    assert len(names) == 290, f"expected 290 val images, found {len(names)}"
    for c in CONDITIONS:
        missing = [n for n in names if not image_path(c, n).exists()]
        assert not missing, f"{c}: {len(missing)} images missing, e.g. {missing[0]}"
    out_dir = Path("out") / a.precision
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for seed in a.seeds:
        det = OnnxDetector(Path("models") / f"yolov8n_s{seed}_{a.precision}.onnx", a.threads)
        for c in CONDITIONS:
            out = out_dir / f"raw_val_{c.replace('/', '_')}_s{seed}.csv"
            if out.exists():
                continue
            t0, n_det = time.time(), 0
            tmp = out.with_suffix(".part")
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "condition", "seed", "det_id", "score", "x1", "y1", "x2", "y2",
                            "n_cand", "cand_scores", "cand_ious", "cand_boxes"])
                for n in names:
                    kept = greedy_nms(*det(cv2.imread(str(image_path(c, n)))), conf=CONF)
                    for i, k in enumerate(kept):
                        w.writerow([n, c, seed, i, f"{k['score']:.5f}", *[f"{v:.2f}" for v in k["box"]],
                                    len(k["cand_scores"]), json.dumps([round(s, 5) for s in k["cand_scores"]]),
                                    json.dumps([round(v, 4) for v in k["cand_ious"]]),
                                    json.dumps([[round(v, 1) for v in b] for b in k["cand_boxes"]])])
                    n_det += len(kept)
            tmp.rename(out)                              # only complete files get the final name
            print(f"{a.precision} s{seed} {c:<24} {n_det:6d} detections  {time.time() - t0:6.0f} s  "
                  f"(total {(time.time() - t_all) / 60:.0f} min)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
