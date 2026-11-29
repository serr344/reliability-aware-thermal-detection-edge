"""Fine-tune COCO-pretrained YOLOv8n on HIT-UAV Person (FP32).

Proposal, Sec. 6.1 / 9:
  - seeds 42, 123, 2026 (one run per seed)
  - detector selection (imgsz, batch, lr, checkpoint) uses the training hold-out only;
    official val and test are never used here
  - selected hyperparameters are then fixed across seeds
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

SEEDS = [42, 123, 2026]
PROJECT = Path("runs/detect").resolve()  # absolute, so Ultralytics doesn't nest it


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/hit-uav-person/data.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--optimizer", default="SGD")  # explicit, otherwise "auto" ignores lr0
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--tag", default="base")  # label for the hyperparameter setting
    args = p.parse_args()

    for seed in args.seeds:
        name = f"yolov8n_{args.tag}_{args.optimizer}_img{args.imgsz}_b{args.batch}_lr{args.lr0}_s{seed}"
        model = YOLO("yolov8n.pt")
        model.train(
            data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            lr0=args.lr0, optimizer=args.optimizer, workers=args.workers, device=args.device, seed=seed,
            deterministic=True, project=str(PROJECT), name=name,
        )
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        # best.pt is chosen by hold-out fitness; report hold-out metrics (mAP conf=0.001 default)
        m = YOLO(best).val(data=args.data, split="val", imgsz=args.imgsz, batch=args.batch,
                           device=args.device, workers=args.workers, plots=False,
                           project=str(PROJECT), name=f"{name}/holdout_val", exist_ok=True)
        print(f"[{name}] HOLDOUT mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f} "
              f"P={m.box.mp:.4f} R={m.box.mr:.4f}")


if __name__ == "__main__":  # required on Windows: dataloader workers re-import this file
    main()
