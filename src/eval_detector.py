"""E1: clean vs. degraded detection (mAP) for the 3 final detectors, on official val or test.

Val run (preliminary, 2026-12): no decisions are tuned on it. Test run (`--split test`): final E1 mAP under
the frozen protocol; nothing is selected or changed from it.
mAP uses Ultralytics' low candidate threshold (conf=0.001), as in the proposal (Sec. 8.1).
Note: Ultralytics P/R are reported at its max-F1 confidence, not at the proposal's operating
confidence 0.25; operating-point P/R and missed-person counts come later with our own matching.

Output: runs/eval/e1_<split>_long.csv (per seed) and runs/eval/e1_<split>_summary.csv (mean ± sd).
Usage : py src/eval_detector.py [--split test]
"""
import argparse
import statistics as st
from pathlib import Path

from ultralytics import YOLO

from corrupt import FUNCS, LEVELS

WEIGHTS = {
    42: "runs/detect/yolov8n_hp_SGD_img800_b8_lr0.01_s42/weights/best.pt",
    123: "runs/detect/yolov8n_final_SGD_img800_b8_lr0.01_s123/weights/best.pt",
    2026: "runs/detect/yolov8n_final_SGD_img800_b8_lr0.01_s2026/weights/best.pt",
}
IMGSZ = 800
OUT = Path("runs/eval").resolve()


def clean_yaml(split="val"):
    root = Path("data/processed/hit-uav-person").resolve()
    y = OUT / f"clean_{split}.yaml"
    # Ultralytics requires a train key even for validation; it is never used here.
    y.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                 f"names:\n  0: person\n")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    split = ap.parse_args().split
    OUT.mkdir(parents=True, exist_ok=True)
    conds = [("clean", "-", clean_yaml(split))] + [
        (c, l, Path(f"data/corrupted/{c}/{l}/data.yaml").resolve()) for c in FUNCS for l in LEVELS]
    kw = dict(split=split, imgsz=IMGSZ, batch=8, device=0, workers=0, plots=False,
              verbose=False, project=str(OUT / f"_{split}"), name="v", exist_ok=True)

    rows = []
    for seed, w in WEIGHTS.items():
        model = YOLO(w)
        for c, l, y in conds:
            b = model.val(data=str(y), **kw).box
            rows.append((seed, c, l, b.map50, b.map, b.mp, b.mr))
            print(f"seed {seed:<5}{c:<16}{l:<9} mAP50={b.map50:.3f} mAP50-95={b.map:.3f}")

    (OUT / f"e1_{split}_long.csv").write_text("seed,corruption,level,mAP50,mAP50-95,P_maxF1,R_maxF1\n" + "".join(
        f"{s},{c},{l},{a:.4f},{m:.4f},{p:.4f},{r:.4f}\n" for s, c, l, a, m, p, r in rows))

    clean = {s: m for s, c, l, a, m, p, r in rows if c == "clean"}
    lines = ["corruption,level,mAP50_mean,mAP50_sd,mAP50-95_mean,mAP50-95_sd,pct_of_clean"]
    print(f"\n{'corruption':<16}{'level':<10}{'mAP50':>14}{'mAP50-95':>16}{'% clean':>9}")
    for c, l, _ in conds:
        sub = [r for r in rows if r[1] == c and r[2] == l]
        a = [r[3] for r in sub]; m = [r[4] for r in sub]
        pct = st.mean(r[4] / clean[r[0]] for r in sub) * 100
        lines.append(f"{c},{l},{st.mean(a):.4f},{st.stdev(a):.4f},{st.mean(m):.4f},{st.stdev(m):.4f},{pct:.1f}")
        print(f"{c:<16}{l:<10}{st.mean(a):>8.3f}±{st.stdev(a):.3f}{st.mean(m):>10.3f}±{st.stdev(m):.3f}{pct:>8.0f}%")
    (OUT / f"e1_{split}_summary.csv").write_text("\n".join(lines) + "\n")
    print("saved", OUT / f"e1_{split}_summary.csv")


if __name__ == "__main__":
    main()
