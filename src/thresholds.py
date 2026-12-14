"""Three-level reliability labels from the reliability probability p (proposal Sec. 6.5, 8).

  reliable   : p >= tau_high, tau_high = smallest threshold whose reliable group is >= 90 % correct
  unreliable : p <  tau_low,  tau_low  = largest threshold whose unreliable group is >= 80 % incorrect
  uncertain  : everything in between
(if the two would overlap, tau_low is capped at tau_high)

Thresholds are selected per seed and per outer fold on the out-of-fold predictions of the OTHER four
folds, then applied to the held-out fold, so no detection is labelled with thresholds chosen on itself.
As in fitting, the rules use condition-balanced weights (every condition counts equally).

Reported per method (equal average over the 16 conditions, then mean over seeds):
  reliable precision, reliable coverage (share of detections labelled reliable),
  incorrect fraction within the unreliable group, share of all incorrect detections labelled unreliable,
  and the share of detections in each label.

Input : runs/reliability/oof_<split>.csv
Output: runs/reliability/labels_<split>.csv, runs/reliability/thresholds_<split>.csv
Usage : py src/thresholds.py
        py src/thresholds.py --target-high 0.95     # E8: stricter target, outputs *_t95.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from paths import PRECISIONS, run_dirs

OUT = Path("runs/reliability")
TARGET_HIGH, TARGET_LOW = 0.90, 0.80
METHODS = ["b1", "b4", "b6", "meta_global", "qarl"]   # b2 has the same ranking (and labels) as b1


def balanced_weights(cond):
    vals, inv, counts = np.unique(cond, return_inverse=True, return_counts=True)
    return (len(cond) / (len(vals) * counts))[inv]


def choose(p, y, w):
    """tau_high, tau_low from predictions p, labels y (1 = correct) and weights w."""
    order = np.argsort(-p)                              # descending p
    ps, ys, ws = p[order], y[order], w[order]
    cw, cc = np.cumsum(ws), np.cumsum(ws * ys)
    prec_top = cc / cw                                  # precision of {p >= ps[i]}
    ok = np.flatnonzero(prec_top >= TARGET_HIGH)
    tau_high = ps[ok.max()] if len(ok) else np.inf      # largest reliable group meeting the target
    order = np.argsort(p)                               # ascending p
    ps, ys, ws = p[order], y[order], w[order]
    cw, ci = np.cumsum(ws), np.cumsum(ws * (1 - ys))
    inc_bottom = ci / cw                                # incorrect fraction of {p <= ps[i]}
    ok = np.flatnonzero(inc_bottom >= TARGET_LOW)
    tau_low = np.nextafter(ps[ok.max()], np.inf) if len(ok) else -np.inf   # p < tau_low
    return tau_high, min(tau_low, tau_high)


def main():
    global OUT, TARGET_HIGH
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--run", "--precision", dest="precision", default="fp32", choices=PRECISIONS,
                    help="fp32 = main analysis; int8 = Pi INT8 detections (E4); e8_* = sensitivity runs (E8)")
    ap.add_argument("--target-high", type=float, default=TARGET_HIGH,
                    help="reliable-group precision target (main 0.90; E8 0.95)")
    a = ap.parse_args()
    TARGET_HIGH = a.target_high
    sfx = "" if abs(a.target_high - 0.90) < 1e-9 else f"_t{round(a.target_high * 100)}"
    OUT = run_dirs(a.precision)["reliability"]

    df = pd.read_csv(OUT / f"oof_{a.split}.csv")
    methods = [m for m in METHODS if m in df.columns]
    y = df["label"].to_numpy(float)
    lab = df[["image", "condition", "seed", "det_id", "label", "fold"]].copy()
    trows = []
    for m in methods:
        out = np.empty(len(df), dtype=object)
        for seed in sorted(df["seed"].unique()):
            for k in sorted(df["fold"].unique()):
                sel = (df["seed"] == seed).to_numpy()
                tr, te = sel & (df["fold"] != k).to_numpy(), sel & (df["fold"] == k).to_numpy()
                th, tl = choose(df[m].to_numpy()[tr], y[tr], balanced_weights(df["condition"].to_numpy()[tr]))
                p = df[m].to_numpy()[te]
                out[te] = np.where(p >= th, "reliable", np.where(p < tl, "unreliable", "uncertain"))
                trows.append({"method": m, "seed": seed, "fold": k, "tau_high": th, "tau_low": tl})
        lab[m] = out
    lab.to_csv(OUT / f"labels_{a.split}{sfx}.csv", index=False)
    pd.DataFrame(trows).to_csv(OUT / f"thresholds_{a.split}{sfx}.csv", index=False)

    rows = []
    for (seed, cond), d in lab.groupby(["seed", "condition"]):
        yc = d["label"].to_numpy()
        for m in methods:
            L = d[m].to_numpy()
            rel, unr = L == "reliable", L == "unreliable"
            rows.append({"seed": seed, "condition": cond, "method": m,
                         "rel_precision": yc[rel].mean() if rel.any() else np.nan,
                         "rel_coverage": rel.mean(),
                         "unrel_incorrect": (1 - yc[unr]).mean() if unr.any() else np.nan,
                         "incorrect_captured": unr[yc == 0].mean() if (yc == 0).any() else np.nan,
                         "share_uncertain": (L == "uncertain").mean(),
                         "share_unreliable": unr.mean()})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"threshold_metrics_{a.split}{sfx}.csv", index=False)
    cols = ["rel_precision", "rel_coverage", "unrel_incorrect", "incorrect_captured",
            "share_uncertain", "share_unreliable"]
    per_seed = r.groupby(["seed", "method"])[cols].mean()
    summ = per_seed.groupby("method").agg(["mean", "std"]).loc[methods]
    print("equal average over 16 conditions, mean (sd) over seeds")
    print(f"targets: reliable >= {TARGET_HIGH:.0%} correct, unreliable >= {TARGET_LOW:.0%} incorrect\n")
    print(f"{'method':<12}" + "".join(f"{c:>21}" for c in cols))
    for m in methods:
        print(f"{m:<12}" + "".join(f"{summ.loc[m, (c, 'mean')]:>14.3f} ({summ.loc[m, (c, 'std')]:.3f})" for c in cols))
    for m in ["b4", "qarl"]:
        if m in methods:
            t = r[r.method == m].groupby("condition")[["rel_precision", "rel_coverage", "unrel_incorrect",
                                                         "incorrect_captured"]].mean()
            print(f"\n{m}: per condition, mean over seeds")
            print(t.loc[["clean"] + sorted(c for c in t.index if c != "clean")].round(3).to_string())
    print(f"\n-> {OUT / f'labels_{a.split}{sfx}.csv'}\n-> {OUT / f'threshold_metrics_{a.split}{sfx}.csv'}")


if __name__ == "__main__":
    main()
