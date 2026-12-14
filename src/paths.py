"""Run directories per detector precision (E4) and sensitivity run (E8).

fp32 (main analysis)          : runs/tables, runs/features, runs/reliability   (unchanged)
int8 (Pi detections, E4)      : runs/int8/{tables,features,reliability}
e8_iou03 (matching IoU 0.3)   : runs/e8_iou03/...   same FP32 detections, relabelled
e8_conf001 (confidence 0.01)  : runs/e8_conf001/... new FP32 detections at conf 0.01
"""
from pathlib import Path

PRECISIONS = ["fp32", "int8", "e8_iou03", "e8_conf001"]


def run_dirs(precision="fp32"):
    base = Path("runs") if precision == "fp32" else Path("runs") / precision
    return {"tables": base / "tables", "features": base / "features", "reliability": base / "reliability"}
