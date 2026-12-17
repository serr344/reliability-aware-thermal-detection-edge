"""Detection-conditioned calibration error D-ECE (Kueppers et al., 2020; proposal Sec. 8).

ECE bins detections by predicted probability only. D-ECE also bins by where the box is and how large
it is, so a model that is well calibrated on average but over-confident for, e.g., small boxes at the
image border is penalised. Fixed binning, identical for every method:
  - probability p           : 5 equal-width bins on [0, 1]
  - box centre x / 640      : 3 equal-width bins
  - box centre y / 512      : 3 equal-width bins
  - box scale sqrt(area) px : 3 bins, edges = tertiles of all val detections (method-independent);
                              for the test split the same val edges are reused (frozen protocol)
  -> 5 x 3 x 3 x 3 = 135 bins;  D-ECE = sum_b (n_b / N) |accuracy_b - mean p_b|
Computed per seed and condition, equal average over the 16 conditions, then mean over seeds (as ECE).
Sparse bins: the share of detections that fall in bins with fewer than 10 detections is reported.
Paired group bootstrap (2,000 resamples of original images) intervals for D-ECE differences (descriptive).

Input : runs/reliability/oof_<split>.csv, runs/features/meta_<split>.csv (kept-box coordinates)
Output: runs/reliability/dece_<split>.csv
Usage : py src/dece.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from paths import PRECISIONS, run_dirs

OUT = Path("runs/reliability")
FEATURES = Path("runs/features")
KEYS = ["image", "condition", "seed", "det_id", "label"]
W, H = 640, 512
P_BINS, LOC_BINS, SCALE_BINS = 5, 3, 3
SPARSE = 10
N_BOOT, SEED = 2000, 0
METHODS = ["b1", "b2", "b4", "b6", "meta_global", "qarl"]
PAIRS = [("qarl", "b4"), ("meta_global", "b4"), ("b4", "b2"), ("b2", "b1")]


def scale_edges(meta):
    """Tertiles of box scale sqrt(area) in px."""
    return np.percentile(np.sqrt(meta["k_area"].to_numpy()), [100 / 3, 200 / 3])


def load(split):
    """OOF / test predictions merged with kept-box coordinates."""
    df = pd.read_csv(OUT / f"oof_{split}.csv")
    meta = pd.read_csv(FEATURES / f"meta_{split}.csv", usecols=KEYS + ["k_x1", "k_y1", "k_x2", "k_y2", "k_area"])
    df = df.merge(meta, on=KEYS, how="left", validate="one_to_one")
    assert df["k_area"].notna().all()
    return df


def box_bins(meta, edges=None):
    """Method-independent bin index from box location and scale (edges: fixed scale edges, else own tertiles)."""
    cx = (meta["k_x1"] + meta["k_x2"]) / 2 / W
    cy = (meta["k_y1"] + meta["k_y2"]) / 2 / H
    sc = np.sqrt(meta["k_area"].to_numpy())
    if edges is None:
        edges = scale_edges(meta)
    bx = np.minimum((cx.to_numpy() * LOC_BINS).astype(int), LOC_BINS - 1)
    by = np.minimum((cy.to_numpy() * LOC_BINS).astype(int), LOC_BINS - 1)
    bs = np.searchsorted(edges, sc, side="right")
    return (bx * LOC_BINS + by) * SCALE_BINS + bs, edges


def dece(p, y, box_bin, w):
    """Weighted D-ECE and the (weighted) share of detections in sparse bins."""
    pb = np.minimum((p * P_BINS).astype(int), P_BINS - 1)
    b = box_bin * P_BINS + pb
    n_bins = LOC_BINS * LOC_BINS * SCALE_BINS * P_BINS
    n = np.bincount(b, w, n_bins); conf = np.bincount(b, w * p, n_bins); acc = np.bincount(b, w * y, n_bins)
    tot = n.sum()
    if tot == 0:
        return np.nan, np.nan
    cnt = np.bincount(b, minlength=n_bins)
    return float(np.abs(acc - conf).sum() / tot), float(n[(cnt > 0) & (cnt < SPARSE)].sum() / tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--run", "--precision", dest="precision", default="fp32", choices=PRECISIONS,
                    help="fp32 = main analysis; int8 = Pi INT8 detections (E4); e8_* = sensitivity runs (E8)")
    a = ap.parse_args()
    global OUT, FEATURES
    OUT = run_dirs(a.precision)["reliability"]
    FEATURES = run_dirs(a.precision)["features"]

    df = load(a.split)
    # Scale edges always come from the val detections, so test bins are fixed before looking at test.
    edges = scale_edges(df if a.split == "val" else load("val"))
    bb, edges = box_bins(df, edges)
    print(f"D-ECE bins: p {P_BINS} x centre-x {LOC_BINS} x centre-y {LOC_BINS} x scale {SCALE_BINS} "
          f"(scale edges {edges[0]:.1f} / {edges[1]:.1f} px) = {P_BINS * LOC_BINS ** 2 * SCALE_BINS}")

    methods = [m for m in METHODS if m in df.columns]
    seeds = sorted(df["seed"].unique())
    conds = ["clean"] + sorted(c for c in df["condition"].unique() if c != "clean")
    groups = [(s, c, np.flatnonzero(((df["seed"] == s) & (df["condition"] == c)).to_numpy()))
              for s in seeds for c in conds]
    y = df["label"].to_numpy(float)
    P = {m: df[m].to_numpy() for m in methods}

    rows = []
    for s, c, ix in groups:
        for m in methods:
            d, sp = dece(P[m][ix], y[ix], bb[ix], np.ones(len(ix)))
            rows.append({"seed": s, "condition": c, "method": m, "dece": d, "sparse_share": sp, "n": len(ix)})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"dece_{a.split}.csv", index=False)

    tab = r.pivot_table(index="condition", columns="method", values="dece")[methods].loc[conds]
    print("\nD-ECE (lower is better), mean over seeds")
    print(tab.round(3).to_string())
    per_seed = r.groupby(["seed", "method"])["dece"].mean().unstack()[methods]
    print("\nD-ECE, equal average over 16 conditions: " +
          ", ".join(f"{m} {per_seed[m].mean():.3f} ± {per_seed[m].std():.3f}" for m in methods))
    sp = r.groupby("method")["sparse_share"].mean()[methods]
    print(f"share of detections in sparse bins (< {SPARSE} detections), mean over seeds and conditions: "
          + ", ".join(f"{m} {sp[m]:.2f}" for m in methods))

    # paired group bootstrap
    images = np.array(sorted(df["image"].unique()))
    img_idx = np.searchsorted(images, df["image"].to_numpy())

    def summary(w):
        out = {}
        for m in methods:
            per = {s: [] for s in seeds}
            for s, _, ix in groups:
                per[s].append(dece(P[m][ix], y[ix], bb[ix], w[ix])[0])
            out[m] = np.mean([np.nanmean(v) for v in per.values()])
        return out

    pairs = [p for p in PAIRS if p[0] in methods and p[1] in methods]
    point = summary(np.ones(len(df)))
    rng = np.random.default_rng(SEED)
    boot = {p: [] for p in pairs}
    for i in range(a.n_boot):
        wi = rng.multinomial(len(images), np.full(len(images), 1 / len(images))).astype(float)
        b = summary(wi[img_idx])
        for p in pairs:
            boot[p].append(b[p[0]] - b[p[1]])
        if (i + 1) % 500 == 0:
            print(f"  bootstrap {i + 1}/{a.n_boot}", flush=True)
    print(f"\npaired group bootstrap ({a.n_boot} resamples of {len(images)} original images), 95 % CI, "
          "negative = better calibrated")
    for p in pairs:
        lo, hi = np.percentile(boot[p], [2.5, 97.5])
        print(f"  D-ECE {p[0]:>11} - {p[1]:<4}: {point[p[0]] - point[p[1]]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    print(f"-> {OUT / f'dece_{a.split}.csv'}")


if __name__ == "__main__":
    main()
