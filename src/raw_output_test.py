"""Step 1 of external NMS: inspect YOLOv8's raw (pre-NMS) output on one image.

1. Letterbox the image exactly like Ultralytics' predictor does.
2. Run the network directly (no NMS) and print the raw output shape.
3. Convert raw boxes (cx, cy, w, h in letterboxed-input pixels) back to original 640x512 pixels.
4. Apply a plain NMS (conf 0.25, IoU 0.70) and compare with Ultralytics' own predict().
If both give the same boxes, our raw pipeline is correct and we can build our own NMS on it.
"""
import argparse

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

p = argparse.ArgumentParser()
p.add_argument("--weights", default="runs/detect/yolov8n_hp_SGD_img800_b8_lr0.01_s42/weights/best.pt")
p.add_argument("--image", default="data/processed/hit-uav-person/images/val/0_100_30_0_03306.jpg")
p.add_argument("--imgsz", type=int, default=800)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
yolo = YOLO(args.weights)
net = yolo.model.to(device).float().eval()
stride = int(net.stride.max())

# --- 1. letterbox (resize keeping aspect ratio + pad to a multiple of the stride)
img0 = cv2.imread(args.image)                          # original, BGR, 512x640x3
img = LetterBox((args.imgsz, args.imgsz), auto=True, stride=stride)(image=img0)
print("original shape :", img0.shape[:2], "-> letterboxed input:", img.shape[:2])
x = torch.from_numpy(img[..., ::-1].transpose(2, 0, 1).copy()).float().div(255)[None].to(device)

# --- 2. raw forward pass, no NMS
with torch.no_grad():
    out = net(x)
raw = out[0] if isinstance(out, (list, tuple)) else out
print("raw output shape:", tuple(raw.shape), "(batch, 4 box + 1 class, candidates)")
raw = raw[0].T                                         # -> [N, 5]: cx, cy, w, h, score
scores = raw[:, 4]
print(f"candidates: {len(raw)} | score > 0.001: {(scores > 0.001).sum().item()} "
      f"| > 0.25: {(scores > 0.25).sum().item()}")

# --- 3. back to original image coordinates
xyxy = ops.xywh2xyxy(raw[:, :4])
xyxy = ops.scale_boxes(x.shape[2:], xyxy, img0.shape[:2])  # undo resize + padding

# --- 4. plain NMS and comparison with Ultralytics
keep_mask = scores > 0.25
b, s = xyxy[keep_mask], scores[keep_mask]
keep = torchvision.ops.nms(b, s, iou_threshold=0.70)
ours = sorted([[*map(lambda v: round(v, 1), bb.tolist()), round(sc.item(), 3)] for bb, sc in zip(b[keep], s[keep])],
              key=lambda r: -r[4])

ref = yolo.predict(args.image, imgsz=args.imgsz, conf=0.25, iou=0.70, verbose=False)[0].boxes
theirs = sorted([[*map(lambda v: round(v, 1), bb.tolist()), round(sc.item(), 3)]
                 for bb, sc in zip(ref.xyxy, ref.conf)], key=lambda r: -r[4])

print(f"\nours ({len(ours)} boxes)            x1, y1, x2, y2, score")
for r in ours: print("  ", r)
print(f"ultralytics ({len(theirs)} boxes)")
for r in theirs: print("  ", r)
max_diff = max((abs(a - c) for o, t in zip(ours, theirs) for a, c in zip(o[:4], t[:4])), default=0)
print(f"\nsame count: {len(ours) == len(theirs)} | max coordinate difference: {max_diff:.2f} px")
