"""Run directories per detector precision (E4).

fp32 (main analysis) : runs/tables, runs/features, runs/reliability   (unchanged)
int8 (Pi detections) : runs/int8/tables, runs/int8/features, runs/int8/reliability
"""
from pathlib import Path

PRECISIONS = ["fp32", "int8"]


def run_dirs(precision="fp32"):
    base = Path("runs") if precision == "fp32" else Path("runs") / precision
    return {"tables": base / "tables", "features": base / "features", "reliability": base / "reliability"}
