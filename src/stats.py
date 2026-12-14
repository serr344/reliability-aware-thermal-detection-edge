"""Statistical comparison and calibration of the reliability methods on val (proposal Sec. 8-9).

Primary effect: QARL - B4 AUROC, averaged equally over the 16 conditions, then over the 3 seeds.
  - Paired group bootstrap (2,000 resamples of ORIGINAL images; an image carries all its boxes, all
    corrupted copies and all seeds): percentile 95 % interval.
  - Two-sided paired group permutation test (10,000 exchanges): for each original image, the QARL and B4
    predictions of all its boxes (all conditions and seeds) are swapped together with probability 0.5.
Other differences (B4 - B1, QARL - B1, MetaDetect+global - B4) get bootstrap intervals only (descriptive).
Calibration: ECE with 15 fixed equal-width bins, per seed and condition, equal average as above;
  paired group bootstrap intervals for ECE differences (descriptive).

Input : runs/reliability/oof_<split>.csv (from reliability.py)
Usage : py src/stats.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from paths import PRECISIONS, run_dirs

OUT = Path("runs/reliability")
N_BOOT, N_PERM, SEED = 2000, 10000, 0
ECE_BINS = 15
PAIRS = [("qarl", "b4"), ("b4", "b1"), ("qarl", "b1"), ("meta_global", "b4")]
ECE_PAIRS = [("qarl", "b4"), ("meta_global", "b4"), ("b4", "b2"), ("qarl", "b2"), ("b2", "b1")]


def auc_from_idx(idx, n_levels, pos_mask, w):
    """Weighted AUROC given each detection's rank level (ties share a level)."""
    pos = np.bincount(idx, w * pos_mask, n_levels)
    neg = np.bincount(idx, w * ~pos_mask, n_levels)
    denom = pos.sum() * neg.sum()
    if denom == 0:
        return np.nan
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / denom)


def auc(s, pos_mask, w):
    u, idx = np.unique(s, return_inverse=True)
    return auc_from_idx(idx, len(u), pos_mask, w)


def ece(p, y, bins=ECE_BINS, w=None):
    """(Weighted) expected calibration error with fixed equal-width bins."""
    w = np.ones(len(p)) if w is None else w
    b = np.minimum((p * bins).astype(int), bins - 1)
    conf = np.bincount(b, w * p, bins); acc = np.bincount(b, w * y, bins)
    tot = w.sum()
    return float(np.abs(acc - conf).sum() / tot) if tot > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--run", "--precision", dest="precision", default="fp32", choices=PRECISIONS,
                    help="fp32 = main analysis; int8 = Pi INT8 detections (E4); e8_* = sensitivity runs (E8)")
    a = ap.parse_args()
    global OUT
    OUT = run_dirs(a.precision)["reliability"]

    df = pd.read_csv(OUT / f"oof_{a.split}.csv")
    methods = [m for m in ["b1", "b2", "b4", "b6", "meta_global", "qarl"] if m in df.columns]
    images = np.array(sorted(df["image"].unique()))
    img_idx = np.searchsorted(images, df["image"].to_numpy())
    groups = [(s, c, np.flatnonzero(((df["seed"] == s) & (df["condition"] == c)).to_numpy()))
              for s in sorted(df["seed"].unique()) for c in sorted(df["condition"].unique())]
    seeds = sorted(df["seed"].unique())
    y = df["label"].to_numpy().astype(bool)

    # precompute rank levels per group and method (scores are fixed; only weights change in the bootstrap)
    levels = {m: [np.unique(df[m].to_numpy()[ix], return_inverse=True) for _, _, ix in groups] for m in methods}

    yf = y.astype(float)
    probs = {m: df[m].to_numpy() for m in methods}

    def summary(w_det):
        """method -> (AUROC, ECE), each: equal average over conditions, then mean over seeds."""
        res = {}
        for m in methods:
            per, per_e = {s: [] for s in seeds}, {s: [] for s in seeds}
            for (s, _, ix), (u, inv) in zip(groups, levels[m]):
                per[s].append(auc_from_idx(inv, len(u), y[ix], w_det[ix]))
                per_e[s].append(ece(probs[m][ix], yf[ix], w=w_det[ix]))
            res[m] = (np.mean([np.nanmean(v) for v in per.values()]),
                      np.mean([np.nanmean(v) for v in per_e.values()]))
        return res

    point = summary(np.ones(len(df)))
    print("AUROC, equal average over 16 conditions, mean over seeds")
    print("  " + ", ".join(f"{m} {point[m][0]:.4f}" for m in methods))
    print("ECE, equal average over 16 conditions, mean over seeds")
    print("  " + ", ".join(f"{m} {point[m][1]:.4f}" for m in methods))

    # paired group bootstrap
    rng = np.random.default_rng(SEED)
    boot = {p: [] for p in PAIRS if p[0] in methods and p[1] in methods}
    boot_e = {p: [] for p in ECE_PAIRS if p[0] in methods and p[1] in methods}
    for i in range(a.n_boot):
        w_img = rng.multinomial(len(images), np.full(len(images), 1 / len(images))).astype(float)
        r = summary(w_img[img_idx])
        for p in boot:
            boot[p].append(r[p[0]][0] - r[p[1]][0])
        for p in boot_e:
            boot_e[p].append(r[p[0]][1] - r[p[1]][1])
        if (i + 1) % 500 == 0:
            print(f"  bootstrap {i + 1}/{a.n_boot}", flush=True)
    print(f"\npaired group bootstrap ({a.n_boot} resamples of {len(images)} original images), 95 % percentile CI")
    for p, v in boot.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"  AUROC {p[0]:>11} - {p[1]:<4}: {point[p[0]][0] - point[p[1]][0]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    for p, v in boot_e.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"  ECE   {p[0]:>11} - {p[1]:<4}: {point[p[0]][1] - point[p[1]][1]:+.4f}  [{lo:+.4f}, {hi:+.4f}]  (negative = better)")

    # paired group permutation test for the primary effect
    if "qarl" in methods and "b4" in methods:
        A, B = df["qarl"].to_numpy(), df["b4"].to_numpy()

        def effect(sa, sb):
            per = {s: [] for s in seeds}
            for s, _, ix in groups:
                w = np.ones(len(ix))
                per[s].append(auc(sa[ix], y[ix], w) - auc(sb[ix], y[ix], w))
            return np.mean([np.nanmean(v) for v in per.values()])

        obs = effect(A, B)
        count = 0
        for i in range(a.n_perm):
            swap = (rng.random(len(images)) < 0.5)[img_idx]
            sa, sb = np.where(swap, B, A), np.where(swap, A, B)
            count += abs(effect(sa, sb)) >= abs(obs) - 1e-12
            if (i + 1) % 2000 == 0:
                print(f"  permutation {i + 1}/{a.n_perm}", flush=True)
        pval = (count + 1) / (a.n_perm + 1)
        print(f"\nprimary effect QARL - B4: {obs:+.4f}, two-sided paired group permutation p = {pval:.4f} "
              f"({a.n_perm} exchanges)")

    # calibration
    rows = []
    for s, c, ix in groups:
        for m in methods:
            rows.append({"seed": s, "condition": c, "method": m,
                         "ece": ece(df[m].to_numpy()[ix], y[ix].astype(float))})
    e = pd.DataFrame(rows)
    e.to_csv(OUT / f"ece_{a.split}.csv", index=False)
    tab = e.pivot_table(index="condition", columns="method", values="ece")[methods]
    order = ["clean"] + sorted(c for c in tab.index if c != "clean")
    print(f"\nECE ({ECE_BINS} bins, lower is better), mean over seeds")
    print(tab.loc[order].round(3).to_string())
    per_seed = e.groupby(["seed", "method"])["ece"].mean().unstack()[methods]
    print("\nECE, equal average over 16 conditions: " +
          ", ".join(f"{m} {per_seed[m].mean():.3f} ± {per_seed[m].std():.3f}" for m in methods))
    print(f"-> {OUT / f'ece_{a.split}.csv'}")


if __name__ == "__main__":
    main()
