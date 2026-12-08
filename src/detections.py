"""Raw YOLOv8 output + external greedy NMS that remembers suppressed candidates (Sec. 6.3).

raw_candidates(): all ~10.5k candidate boxes in ORIGINAL image pixels (verified in raw_output_test.py).
greedy_nms():     standard greedy NMS, but for every kept box it also returns the indices of the
                  candidates it suppressed. These are the inputs for the MetaDetect features.
Convention: candidates are all boxes with score >= conf (same threshold as the detections);
the kept box itself is counted in its group (proposal: "The kept box is included in its group count").
"""
import cv2
import torch
from torchvision.ops import box_iou
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

NMS_IOU = 0.70


def raw_candidates(net, img0, imgsz=800):
    """Return (boxes_xyxy [N,4], scores [N]) for ALL candidates, in original image pixels."""
    stride = int(net.stride.max())
    device = next(net.parameters()).device
    img = LetterBox((imgsz, imgsz), auto=True, stride=stride)(image=img0)
    x = torch.from_numpy(img[..., ::-1].transpose(2, 0, 1).copy()).float().div(255)[None].to(device)
    with torch.no_grad():
        out = net(x)
    raw = (out[0] if isinstance(out, (list, tuple)) else out)[0].T     # [N, 5]
    boxes = ops.scale_boxes(x.shape[2:], ops.xywh2xyxy(raw[:, :4]), img0.shape[:2])
    return boxes, raw[:, 4]


def greedy_nms(boxes, scores, conf=0.25, iou_thr=NMS_IOU):
    """Greedy NMS that records suppressed candidates.

    Returns a list of dicts, one per kept box (highest score first):
      box, score, cand_scores (kept + suppressed), cand_ious (IoU of each candidate with the kept box),
      cand_boxes (xyxy of each candidate)
    """
    m = scores >= conf
    boxes, scores = boxes[m], scores[m]
    order = scores.argsort(descending=True)
    boxes, scores = boxes[order], scores[order]

    alive = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
    kept = []
    for i in range(len(boxes)):
        if not alive[i]:
            continue                                   # already suppressed by a higher-scoring box
        ious = box_iou(boxes[i:i + 1], boxes)[0]   # IoU of box i with every candidate
        group = alive & (ious > iou_thr)               # still-alive boxes overlapping box i (includes i)
        alive &= ~group                                # remove the whole group from the list
        kept.append({
            "box": boxes[i].tolist(),
            "score": scores[i].item(),
            "cand_scores": scores[group].tolist(),     # first one is the kept box itself
            "cand_ious": ious[group].tolist(),
            "cand_boxes": boxes[group].tolist(),       # xyxy of every candidate in the group
        })
    return kept


if __name__ == "__main__":
    # Demo on the same val image as raw_output_test.py
    from ultralytics import YOLO

    w = "runs/detect/yolov8n_hp_SGD_img800_b8_lr0.01_s42/weights/best.pt"
    f = "data/processed/hit-uav-person/images/val/0_100_30_0_03306.jpg"
    yolo = YOLO(w)
    net = yolo.model.to("cuda" if torch.cuda.is_available() else "cpu").float().eval()

    boxes, scores = raw_candidates(net, cv2.imread(f))
    kept = greedy_nms(boxes, scores)

    print(f"candidates >= 0.25: {(scores >= 0.25).sum().item()} -> kept after NMS: {len(kept)}\n")
    print(f"{'score':>6} {'n_cand':>6} {'cand scores (min/mean/max)':>28} {'cand IoU (min/mean)':>20}")
    for k in kept:
        cs, ci = k["cand_scores"], k["cand_ious"]
        print(f"{k['score']:6.3f} {len(cs):6d} {min(cs):9.3f}/{sum(cs)/len(cs):.3f}/{max(cs):.3f}"
              f" {min(ci):12.2f}/{sum(ci)/len(ci):.2f}")
    print(f"\ntotal candidates in groups: {sum(len(k['cand_scores']) for k in kept)} (should equal the first number)")

    ref = yolo.predict(f, imgsz=800, conf=0.25, iou=NMS_IOU, verbose=False)[0].boxes
    print("same kept boxes as Ultralytics:", sorted(round(k["score"], 3) for k in kept) ==
          sorted(round(c, 3) for c in ref.conf.tolist()))
