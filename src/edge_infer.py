"""Edge inference without PyTorch: ONNX Runtime + NumPy + OpenCV (Raspberry Pi 5 and laptop).

Same pipeline as src/detections.py (PyTorch), so FP32 / INT8 on the Pi produce the same kind of output:
  letterbox()      : Ultralytics LetterBox(auto=True, stride 32), 640x512 -> 800x640 input (no padding)
  OnnxDetector     : NMS-free YOLOv8n ONNX model -> ALL raw candidates in original image pixels
  greedy_nms()     : the same greedy NMS (conf 0.25, IoU 0.70) that records each kept box's candidates
Only needs: numpy, opencv-python(-headless), onnxruntime.
"""
import numpy as np
import cv2

NMS_IOU = 0.70


def letterbox(img0, imgsz=800, stride=32):
    """Ultralytics LetterBox(auto=True, center=True). Returns the padded image (HWC, BGR)."""
    h, w = img0.shape[:2]
    r = min(imgsz / h, imgsz / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = np.mod(imgsz - new_unpad[0], stride) / 2, np.mod(imgsz - new_unpad[1], stride) / 2
    img = cv2.resize(img0, new_unpad, interpolation=cv2.INTER_LINEAR) if (w, h) != new_unpad else img0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def to_input(img):
    """HWC BGR uint8 -> 1x3xHxW float32 RGB in [0, 1]."""
    return np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0


def scale_boxes(in_shape, boxes, orig_shape):
    """Undo letterbox (Ultralytics ops.scale_boxes) and clip to the original image."""
    gain = min(in_shape[0] / orig_shape[0], in_shape[1] / orig_shape[1])
    pad_x = round((in_shape[1] - orig_shape[1] * gain) / 2 - 0.1)
    pad_y = round((in_shape[0] - orig_shape[0] * gain) / 2 - 0.1)
    b = boxes.copy()
    b[:, [0, 2]] -= pad_x
    b[:, [1, 3]] -= pad_y
    b /= gain
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, orig_shape[1])
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, orig_shape[0])
    return b


class OnnxDetector:
    def __init__(self, path, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def __call__(self, img0, imgsz=800):
        """Return (boxes_xyxy [N,4], scores [N]) for ALL candidates, in original image pixels."""
        img = letterbox(img0, imgsz)
        raw = self.sess.run(None, {self.name: to_input(img)})[0][0].T          # [N, 5]: cx, cy, w, h, score
        xy, wh = raw[:, :2], raw[:, 2:4]
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
        return scale_boxes(img.shape[:2], boxes, img0.shape[:2]), raw[:, 4]


def box_iou(a, b):
    """IoU between one box a [4] and boxes b [M,4] (same definition as torchvision.ops.box_iou)."""
    iw = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


def greedy_nms(boxes, scores, conf=0.25, iou_thr=NMS_IOU):
    """NumPy version of detections.greedy_nms: same output (kept boxes + their candidate groups)."""
    m = scores >= conf
    boxes, scores = boxes[m], scores[m]
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    alive = np.ones(len(boxes), bool)
    kept = []
    for i in range(len(boxes)):
        if not alive[i]:
            continue
        ious = box_iou(boxes[i], boxes)
        group = alive & (ious > iou_thr)
        alive &= ~group
        kept.append({"box": boxes[i].tolist(), "score": float(scores[i]),
                     "cand_scores": scores[group].tolist(), "cand_ious": ious[group].tolist(),
                     "cand_boxes": boxes[group].tolist()})
    return kept


def pair_kept(a, b, iou=0.9):
    """Pair kept boxes of two runs by IoU >= iou (greedy, highest IoU first). Returns list of (i, j)."""
    if not a or not b:
        return []
    A, B = np.array([k["box"] for k in a]), np.array([k["box"] for k in b])
    M = np.stack([box_iou(x, B) for x in A])
    pairs, used_a, used_b = [], set(), set()
    for f in np.argsort(-M, axis=None):
        i, j = divmod(int(f), M.shape[1])
        if M[i, j] < iou:
            break
        if i not in used_a and j not in used_b:
            pairs.append((i, j)); used_a.add(i); used_b.add(j)
    return pairs
