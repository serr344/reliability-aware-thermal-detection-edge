"""E4: FP32 (laptop) vs. INT8 (Raspberry Pi) reliability on val, side by side.

Both precisions are scored on the same 289 original val images, but the detection sets differ
(INT8 keeps different boxes), so the comparison is at the level of the summary metric, not per box.

  - AUROC and ECE per method: FP32, INT8 and INT8 - FP32, equal average over 16 conditions,
    then mean over seeds (as stats.py).
  - Gap change: (A - B)_INT8 - (A - B)_FP32, e.g. does the layer's advantage over the raw score grow?
  - Paired group bootstrap (2,000 resamples of original images): one image weight vector is applied
    to both precisions, so the image-level pairing is kept. 95 % percentile intervals, descriptive.
  - Score discretisation: distinct score values and share of tied detections per seed and condition.

Input : runs/reliability/oof_val.csv, runs/int8/reliability/oof_val.csv
Output: runs/int8/reliability/e4_compare_val.csv
Usage : py src/e4_compare.py
"""
import argparse

import numpy as np
import pandas as pd
from paths import run_dirs
from stats import auc_from_idx, ece

N_BOOT, SEED = 2000, 0
METHODS = ["b1", "b2", "b4", "meta_global", "qarl"]
GAPS = [("b4", "b1"), ("qarl", "b1"), ("qarl", "b4")]


class Prec:
    """One precision's out-of-fold predictions, with rank levels precomputed per (seed, condition)."""

    def __init__(self, df, images):
        self.img_idx = np.searchsorted(images, df["image"].to_numpy())
        self.y = df["label"].to_numpy().astype(bool)
        self.seeds = sorted(df["seed"].unique())
        self.groups = [(s, c, np.flatnonzero(((df["seed"] == s) & (df["condition"] == c)).to_numpy()))
                       for s in self.seeds for c in sorted(df["condition"].unique())]
        self.p = {m: df[m].to_numpy() for m in METHODS}
        self.levels = {m: [np.unique(self.p[m][ix], return_inverse=True) for _, _, ix in self.groups]
                       for m in METHODS}

    def summary(self, w_img):
        """method -> (AUROC, ECE): equal average over conditions, then mean over seeds."""
        w = w_img[self.img_idx]
        res = {}
        for m in METHODS:
            a, e = {s: [] for s in self.seeds}, {s: [] for s in self.seeds}
            for (s, _, ix), (u, inv) in zip(self.groups, self.levels[m]):
                a[s].append(auc_from_idx(inv, len(u), self.y[ix], w[ix]))
                e[s].append(ece(self.p[m][ix], self.y[ix].astype(float), w=w[ix]))
            res[m] = (np.mean([np.nanmean(v) for v in a.values()]),
                      np.mean([np.nanmean(v) for v in e.values()]))
        return res


def discretisation(df, label):
    rows = []
    for (s, c), g in df.groupby(["seed", "condition"]):
        for m in ["b1", "qarl"]:
            v = g[m].to_numpy()
            _, cnt = np.unique(v, return_counts=True)
            rows.append({"precision": label, "method": m, "seed": s, "condition": c,
                         "distinct": len(cnt), "n": len(v), "tied_share": cnt[cnt > 1].sum() / len(v)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    fp = pd.read_csv(run_dirs("fp32")["reliability"] / f"oof_{a.split}.csv")
    q8 = pd.read_csv(run_dirs("int8")["reliability"] / f"oof_{a.split}.csv")
    images = np.array(sorted(set(fp["image"]) | set(q8["image"])))
    print(f"{len(images)} original images; detections FP32 {len(fp)}, INT8 {len(q8)}")
    P = {"fp32": Prec(fp, images), "int8": Prec(q8, images)}

    ones = np.ones(len(images))
    pt = {k: v.summary(ones) for k, v in P.items()}

    rng = np.random.default_rng(SEED)
    bs = []
    for i in range(a.n_boot):
        w = rng.multinomial(len(images), np.full(len(images), 1 / len(images))).astype(float)
        bs.append({k: v.summary(w) for k, v in P.items()})
        if (i + 1) % 500 == 0:
            print(f"  bootstrap {i + 1}/{a.n_boot}", flush=True)

    def ci(f):
        v = np.array([f(r) for r in bs])
        return f(pt), *np.percentile(v, [2.5, 97.5])

    rows = []
    for j, metric in enumerate(["AUROC", "ECE"]):
        print(f"\n{metric}, equal average over 16 conditions, mean over seeds; "
              f"paired group bootstrap 95 % CI ({a.n_boot} resamples)")
        print(f"  {'method':<12}{'FP32':>8}{'INT8':>8}   INT8 - FP32")
        for m in METHODS:
            d, lo, hi = ci(lambda r: r["int8"][m][j] - r["fp32"][m][j])
            print(f"  {m:<12}{pt['fp32'][m][j]:8.4f}{pt['int8'][m][j]:8.4f}   {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
            rows.append({"metric": metric, "quantity": f"{m} int8-fp32", "fp32": pt["fp32"][m][j],
                         "int8": pt["int8"][m][j], "estimate": d, "ci_low": lo, "ci_high": hi})
        print(f"  gap change (A - B)_INT8 - (A - B)_FP32")
        for x, z in GAPS:
            gf = pt["fp32"][x][j] - pt["fp32"][z][j]
            gi = pt["int8"][x][j] - pt["int8"][z][j]
            d, lo, hi = ci(lambda r: (r["int8"][x][j] - r["int8"][z][j]) - (r["fp32"][x][j] - r["fp32"][z][j]))
            print(f"  {x + ' - ' + z:<12}{gf:+8.4f}{gi:+8.4f}   {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
            rows.append({"metric": metric, "quantity": f"({x}-{z}) int8-fp32", "fp32": gf, "int8": gi,
                         "estimate": d, "ci_low": lo, "ci_high": hi})

    # per-condition AUROC change (point estimates)
    def per_cond(df):
        out = []
        for (s, c), g in df.groupby(["seed", "condition"]):
            y = g["label"].to_numpy().astype(bool)
            for m in ["b1", "b4", "qarl"]:
                u, inv = np.unique(g[m].to_numpy(), return_inverse=True)
                out.append({"seed": s, "condition": c, "method": m,
                            "auroc": auc_from_idx(inv, len(u), y, np.ones(len(g)))})
        return pd.DataFrame(out).pivot_table(index="condition", columns="method", values="auroc")
    d = (per_cond(q8) - per_cond(fp))[["b1", "b4", "qarl"]]
    order = ["clean"] + sorted(c for c in d.index if c != "clean")
    print("\nAUROC change INT8 - FP32 per condition, mean over seeds")
    print(d.loc[order].round(3).to_string())

    disc = pd.concat([discretisation(fp, "fp32"), discretisation(q8, "int8")])
    t = disc.groupby(["method", "precision"])[["distinct", "n", "tied_share"]].mean()
    print("\nscore discretisation per seed and condition (mean): distinct values, detections, "
          "share of detections tied with another")
    print(t.round(3).to_string())

    out = run_dirs("int8")["reliability"] / f"e4_compare_{a.split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
