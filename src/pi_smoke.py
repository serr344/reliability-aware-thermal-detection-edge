"""Pi smoke test, Raspberry Pi side (run inside the copied pi_bundle folder).

Checks that FP32 and INT8 ONNX models run on the Pi with the same pipeline as the laptop and give the
same detections, and gives a FIRST rough timing. This is not E6: E6 measures properly later (warm-up,
many images, per-stage times, memory, temperature).

Usage (on the Pi, inside pi_bundle/):  python3 pi_smoke.py
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from edge_infer import OnnxDetector, greedy_nms, pair_kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()

    import onnxruntime as ort
    print(f"{platform.machine()} | Python {platform.python_version()} | onnxruntime {ort.__version__} | "
          f"opencv {cv2.__version__} | threads {a.threads}")
    ref = {r["image"]: r for r in json.loads(Path(f"ref_s{a.seed}.json").read_text())}
    imgs = {f: cv2.imread(str(Path("images") / f)) for f in ref}
    on_pi = {}
    for prec in ["fp32", "int8"]:
        det = OnnxDetector(Path("models") / f"yolov8n_s{a.seed}_{prec}.onnx", a.threads)
        first = next(iter(imgs.values()))
        for _ in range(a.warmup):
            greedy_nms(*det(first))
        t_det, t_nms, n_ref, n_pi, n_pair, sdiff = [], [], 0, 0, 0, []
        for f, img in imgs.items():
            t0 = time.perf_counter(); b, s = det(img)
            t1 = time.perf_counter(); k = greedy_nms(b, s)
            t2 = time.perf_counter()
            t_det.append(t1 - t0); t_nms.append(t2 - t1)
            on_pi.setdefault(prec, {})[f] = k
            r = ref[f][prec]
            p = pair_kept(r, k)
            n_ref, n_pi, n_pair = n_ref + len(r), n_pi + len(k), n_pair + len(p)
            sdiff += [abs(r[i]["score"] - k[j]["score"]) for i, j in p]
        print(f"{prec.upper()}: kept laptop {n_ref} / Pi {n_pi}, paired {n_pair} ({n_pair / max(n_ref, 1):.1%}), "
              f"max |score diff| {max(sdiff, default=0):.4f}")
        print(f"      detector {1000 * np.median(t_det):.0f} ms, NMS {1000 * np.median(t_nms):.1f} ms "
              f"(median of {len(imgs)} images, incl. letterbox) -> ~{1 / np.median(np.add(t_det, t_nms)):.1f} FPS")

    # INT8 vs FP32, both on the Pi: the comparison that matters for E4
    n32 = sum(len(v) for v in on_pi["fp32"].values())
    n8 = sum(len(v) for v in on_pi["int8"].values())
    p9 = [pair_kept(on_pi["fp32"][f], on_pi["int8"][f], 0.9) for f in imgs]
    p5 = sum(len(pair_kept(on_pi["fp32"][f], on_pi["int8"][f], 0.5)) for f in imgs)
    sd = [abs(on_pi["fp32"][f][i]["score"] - on_pi["int8"][f][j]["score"]) for f, p in zip(imgs, p9) for i, j in p]
    print(f"INT8 vs FP32 on the Pi: kept {n32} vs {n8}, paired at IoU>=0.9 {sum(map(len, p9)) / max(n32, 1):.1%}, "
          f"at IoU>=0.5 {p5 / max(n32, 1):.1%}; mean |score diff| {np.mean(sd) if sd else 0:.3f}, "
          f"max {max(sd, default=0):.3f}")


if __name__ == "__main__":
    main()
