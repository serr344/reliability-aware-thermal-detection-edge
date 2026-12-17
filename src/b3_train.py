"""B3 MC Dropout detector: YOLOv8n with dropout in the detection head (proposal Sec. 4, B3 secondary).

Same fine-tuning as the main detector (src/train.py, frozen setting "final": SGD, imgsz 800, batch 8,
lr0 0.01, 100 epochs, COCO-pretrained yolov8n.pt, same seed, deterministic), except that an
nn.Dropout(p) is inserted before the last 1x1 convolution of every box (cv2) and class (cv3) branch of
the Detect head, i.e. on the 64 / 80-channel features that produce the box distribution and the score.
Dropout is active during training; at test time src/b3_mc.py switches it on again for T stochastic passes.
best.pt is chosen by the same hold-out fitness as the main detector (official val / test are not used).

Usage:
  py src/b3_train.py --seeds 42
  py src/b3_train.py --seeds 123 2026
Output: runs/detect/yolov8n_mcdrop<p>_SGD_img800_b8_lr0.01_s<seed>/weights/best.pt
"""
import argparse
from pathlib import Path

from torch import nn
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

PROJECT = Path("runs/detect").resolve()
P_DROP = 0.1


def add_dropout(model, p):
    """Insert nn.Dropout(p) before the final conv of each Detect box / class branch (in place)."""
    head = model.model[-1]
    n = 0
    for branches in (head.cv2, head.cv3):
        for i, seq in enumerate(branches):
            if any(isinstance(m, nn.Dropout) for m in seq):
                continue                                   # already has dropout (e.g. loaded checkpoint)
            layers = list(seq)
            branches[i] = nn.Sequential(*layers[:-1], nn.Dropout(p), layers[-1])
            n += 1
    return n


class DropoutTrainer(DetectionTrainer):
    """DetectionTrainer whose model gets head dropout after the pretrained weights are loaded."""
    p = P_DROP

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        n = add_dropout(model, self.p)
        print(f"B3: inserted nn.Dropout({self.p}) in {n} head branches")
        return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hit-uav-person/data.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--p", type=float, default=P_DROP, help="dropout probability")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    DropoutTrainer.p = a.p

    for seed in a.seeds:
        name = f"yolov8n_mcdrop{a.p}_SGD_img{a.imgsz}_b{a.batch}_lr{a.lr0}_s{seed}"
        model = YOLO("yolov8n.pt")
        model.train(trainer=DropoutTrainer, data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                    lr0=a.lr0, optimizer="SGD", workers=a.workers, device=a.device, seed=seed,
                    deterministic=True, project=str(PROJECT), name=name)
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        net = YOLO(best)
        n_drop = sum(isinstance(m, nn.Dropout) for m in net.model.modules())
        assert n_drop == 6, f"expected 6 dropout layers in {best}, found {n_drop}"
        m = net.val(data=a.data, split="val", imgsz=a.imgsz, batch=a.batch, device=a.device,
                    workers=a.workers, plots=False, project=str(PROJECT), name=f"{name}/holdout_val",
                    exist_ok=True)
        print(f"[{name}] HOLDOUT (dropout off) mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f} "
              f"P={m.box.mp:.4f} R={m.box.mr:.4f}")


if __name__ == "__main__":  # required on Windows: dataloader workers re-import this file
    main()
