"""Training-only pilot: how much does each corruption hurt the detector? (Sec. 6.2)

Corrupts the training HOLD-OUT (never val/test), evaluates one trained detector on each
corruption/level, and prints mAP relative to clean. Used only to sanity-check severity
before freezing Table 1 settings.
"""
import argparse
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

from corrupt import FUNCS, LEVELS, SRC, apply

TMP = Path("runs/corruption_pilot/holdout").resolve()


def build(c, li):
    root = TMP / c / LEVELS[li]
    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "val").mkdir(parents=True, exist_ok=True)
    for p in sorted((SRC / "images" / "holdout").glob("*.jpg")):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(root / "images" / "val" / (p.stem + ".png")), apply(img, p.name, c, li))
        shutil.copy2(SRC / "labels" / "holdout" / (p.stem + ".txt"), root / "labels" / "val")
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/val\nval: images/val\nnames:\n  0: person\n")
    return yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/yolov8n_hp_SGD_img800_b8_lr0.01_s42/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--only", nargs="+", default=list(FUNCS), help="subset of corruptions")
    args = ap.parse_args()
    model = YOLO(args.weights)
    kw = dict(imgsz=args.imgsz, batch=8, device=0, workers=0, plots=False, verbose=False,
              project=str(TMP / "_val"), name="v", exist_ok=True)

    clean = model.val(data="data/processed/hit-uav-person/data.yaml", split="val", **kw).box
    rows = [("clean", "-", clean.map50, clean.map)]
    for c in args.only:
        shutil.rmtree(TMP / c, ignore_errors=True)
        for li in range(3):
            m = model.val(data=str(build(c, li)), split="val", **kw).box
            rows.append((c, LEVELS[li], m.map50, m.map))

    print(f"\n{'corruption':<16}{'level':<10}{'mAP50':>8}{'mAP50-95':>10}{'% of clean':>12}")
    for c, l, m50, m in rows:
        print(f"{c:<16}{l:<10}{m50:>8.3f}{m:>10.3f}{100 * m / clean.map:>11.0f}%")
    out = Path(f"runs/corruption_pilot/pilot_results_{'_'.join(args.only) if len(args.only) < len(FUNCS) else 'all'}.csv")
    out.write_text("corruption,level,mAP50,mAP50-95,pct_of_clean\n" + "".join(
        f"{c},{l},{m50:.4f},{m:.4f},{100 * m / clean.map:.1f}\n" for c, l, m50, m in rows))
    print("saved", out)


if __name__ == "__main__":
    main()
