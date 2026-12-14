"""E6 preparation (laptop): training data + tuned settings for one deployable B4 and QARL model per precision.

The reliability results come from out-of-fold models (reliability.py); a deployed system would use ONE model
fitted on all labelled val detections. For the timing benchmark we therefore tune once on all val detections of
one seed (same grouped inner 3-fold CV and grid as reliability.py) and save the training matrix + settings.
The model itself is fitted on the Pi (pi_bench.py), so the scikit-learn versions of laptop and Pi do not
have to match (pickled models are version-specific). These models are only used for timing / demo, never for
the reported reliability metrics.

Output: runs/edge/pi_bundle/deploy/train_<precision>_s<seed>.npz  (X_b4, X_qarl, y, w, params as JSON)
Usage : py src/fit_deploy.py                     # fp32 and int8, seed 42
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from edge_features import GLOBAL, LOCAL, META_NAMES
from paths import PRECISIONS, run_dirs
from reliability import KEYS, balanced_weights, tune

OUT = Path("runs/edge/pi_bundle/deploy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precisions", nargs="+", default=PRECISIONS, choices=PRECISIONS)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for prec in a.precisions:
        f = run_dirs(prec)["features"]
        df = pd.read_csv(f / "meta_val.csv").merge(pd.read_csv(f / "quality_val.csv"), on=KEYS,
                                                   how="left", validate="one_to_one")
        df = df[df["seed"] == a.seed].reset_index(drop=True)
        meta_cols = [c for c in pd.read_csv(f / "meta_val.csv", nrows=0).columns if c not in KEYS]
        assert meta_cols == META_NAMES, "feature order differs from edge_features.META_NAMES"
        y, g, c = df["label"].to_numpy(int), df["image"].to_numpy(), df["condition"].to_numpy()
        sets = {"b4": META_NAMES, "qarl": META_NAMES + GLOBAL + LOCAL}
        X, params = {}, {}
        for m, cols in sets.items():
            X[m] = df[cols].to_numpy(float)
            params[m] = tune(X[m], y, g, c)
            print(f"{prec} s{a.seed} {m:<5}: {len(df)} detections, {len(cols)} features, {params[m]}", flush=True)
        path = OUT / f"train_{prec}_s{a.seed}.npz"
        np.savez_compressed(path, X_b4=X["b4"], X_qarl=X["qarl"], y=y, w=balanced_weights(c),
                            params=json.dumps(params))
        print(f"-> {path}")


if __name__ == "__main__":
    main()
