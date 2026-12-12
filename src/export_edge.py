"""Pi smoke test, laptop side: NMS-free ONNX export (FP32), static INT8 quantisation, checks, Pi bundle.

Proposal Sec. 6.3 / 6.6: the detector is exported WITHOUT built-in NMS; FP32 and INT8 run on the
Raspberry Pi 5 through the same backend (here ONNX Runtime, CPU); INT8 calibration uses representative
detector-TRAINING images (never val / test).

Steps per seed:
  1. Ultralytics export -> ONNX, static input 1x3x640x800 (the letterboxed 640x512 image), output = raw
     candidates [1, 5, N] (cx, cy, w, h, person score), no NMS          -> weights/edge/yolov8n_s<seed>_fp32.onnx
  2. INT8: ONNX Runtime static quantisation (QDQ, per-channel weights int8, activations uint8, MinMax),
     calibrated on N random TRAIN images (seed 0). All LEARNED convolutions are quantised. The detection
     head's fixed decoding stays FP32: the DFL convolution (fixed weights 0..15 that turn the box
     distribution into a distance) and the post-processing nodes (box decoding, final concat of boxes in
     pixels with scores in [0, 1], which one shared 8-bit scale would destroy). In a cloud test with 12
     calibration images, also quantising the DFL conv shifted boxes a lot (40 % of kept boxes paired at
     IoU >= 0.9 vs. 83 % when it stays FP32; 97 % at IoU >= 0.5 in both).      -> ..._int8.onnx
  3. Checks on n val (clean) images:
       PyTorch (src/detections.py) vs. FP32 ONNX: raw score difference, kept boxes after our greedy NMS
       FP32 ONNX vs. INT8 ONNX: share of kept boxes paired (IoU >= 0.9), score difference
  4. Pi bundle runs/edge/pi_bundle/: both models, the check images, laptop reference outputs,
     src/edge_infer.py and src/pi_smoke.py -> copy this folder to the Pi.

Usage: py src/export_edge.py                (seed 42 only: smoke test)
       py src/export_edge.py --seeds 42 123 2026
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from detections import greedy_nms as torch_nms, raw_candidates
from edge_infer import OnnxDetector, greedy_nms, letterbox, pair_kept, to_input
from match import WEIGHTS

DATA = Path("data/processed/hit-uav-person/images")
EDGE = Path("weights/edge")
BUNDLE = Path("runs/edge/pi_bundle")
IMGSZ = (640, 800)                          # letterboxed 640x512 -> 800x640 (h, w)


def export_fp32(seed):
    out = EDGE / f"yolov8n_s{seed}_fp32.onnx"
    if not out.exists():
        p = YOLO(WEIGHTS[seed]).export(format="onnx", imgsz=list(IMGSZ), opset=17, simplify=True,
                                       dynamic=False, nms=False)
        EDGE.mkdir(parents=True, exist_ok=True)
        shutil.move(p, out)
    return out


def quantize_int8(fp32, seed, n_calib):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    import onnx

    out = EDGE / f"yolov8n_s{seed}_int8.onnx"
    if out.exists():
        return out
    pre = EDGE / f"yolov8n_s{seed}_fp32_pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    model = onnx.load(str(pre))
    head = sorted({n.name for n in model.graph.node
                   if "/model.22/" in n.name and (n.op_type != "Conv" or "/dfl/" in n.name)})
    print(f"  INT8: {len(model.graph.node)} nodes, {len(head)} fixed head nodes (DFL + decoding) kept FP32")

    files = sorted((DATA / "train").glob("*.jpg"))
    calib = [files[i] for i in np.random.default_rng(0).choice(len(files), n_calib, replace=False)]
    name = model.graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            f = next(self.it, None)
            return None if f is None else {name: to_input(letterbox(cv2.imread(str(f))))}

    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=head)
    pre.unlink()
    print(f"  INT8 calibrated on {n_calib} train images (seed 0)")
    return out


def check(seed, fp32, int8, images):
    net = YOLO(WEIGHTS[seed]).model.to("cuda" if torch.cuda.is_available() else "cpu").float().eval()
    d32, d8 = OnnxDetector(fp32), OnnxDetector(int8)
    ref, raw_diff = [], []
    n_pt = n_32 = n_8 = pair_32 = pair_8 = pair_8_05 = 0
    sd_32, sd_8 = [], []
    for f in images:
        img0 = cv2.imread(str(f))
        b_pt, s_pt = raw_candidates(net, img0)
        k_pt = torch_nms(b_pt, s_pt)
        b32, s32 = d32(img0); k32 = greedy_nms(b32, s32)
        b8, s8 = d8(img0); k8 = greedy_nms(b8, s8)
        raw_diff.append(np.abs(s_pt.cpu().numpy() - s32).max())
        p32, p8 = pair_kept(k_pt, k32), pair_kept(k32, k8)
        n_pt, n_32, n_8 = n_pt + len(k_pt), n_32 + len(k32), n_8 + len(k8)
        pair_32, pair_8 = pair_32 + len(p32), pair_8 + len(p8)
        pair_8_05 += len(pair_kept(k32, k8, 0.5))
        sd_32 += [abs(k_pt[i]["score"] - k32[j]["score"]) for i, j in p32]
        sd_8 += [abs(k32[i]["score"] - k8[j]["score"]) for i, j in p8]
        ref.append({"image": f.name,
                    "fp32": [{"box": k["box"], "score": k["score"]} for k in k32],
                    "int8": [{"box": k["box"], "score": k["score"]} for k in k8]})
    print(f"  PyTorch vs FP32 ONNX: max raw score diff {max(raw_diff):.2e}; kept {n_pt} vs {n_32}, "
          f"paired {pair_32} ({pair_32 / max(n_pt, 1):.1%}), max kept-score diff {max(sd_32, default=0):.2e}")
    print(f"  FP32 vs INT8 ONNX   : kept {n_32} vs {n_8}, paired at IoU>=0.9 {pair_8 / max(n_32, 1):.1%}, "
          f"at IoU>=0.5 {pair_8_05 / max(n_32, 1):.1%} of FP32; mean |score diff| "
          f"{np.mean(sd_8) if sd_8 else 0:.3f}, max {max(sd_8, default=0):.3f} (IoU>=0.9 pairs)")
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--n-check", type=int, default=20)
    a = ap.parse_args()

    val = sorted((DATA / "val").glob("*.jpg"))
    images = [val[i] for i in sorted(np.random.default_rng(0).choice(len(val), a.n_check, replace=False))]
    (BUNDLE / "models").mkdir(parents=True, exist_ok=True)
    (BUNDLE / "images").mkdir(parents=True, exist_ok=True)
    for f in images:
        shutil.copy(f, BUNDLE / "images" / f.name)
    for seed in a.seeds:
        print(f"seed {seed}")
        fp32 = export_fp32(seed)
        int8 = quantize_int8(fp32, seed, a.n_calib)
        print(f"  size: FP32 {fp32.stat().st_size / 1e6:.1f} MB, INT8 {int8.stat().st_size / 1e6:.1f} MB")
        ref = check(seed, fp32, int8, images)
        for p in (fp32, int8):
            shutil.copy(p, BUNDLE / "models" / p.name)
        (BUNDLE / f"ref_s{seed}.json").write_text(json.dumps(ref))
    for s in ["edge_infer.py", "pi_smoke.py"]:
        shutil.copy(Path("src") / s, BUNDLE / s)
    print(f"\nPi bundle -> {BUNDLE}  (copy this whole folder to the Pi)")


if __name__ == "__main__":
    main()
