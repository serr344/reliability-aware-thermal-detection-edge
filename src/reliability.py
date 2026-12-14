"""Fit and evaluate per-detection reliability models on val with grouped cross-validation (Sec. 6.4, 9).

Methods (all learned ones: same classifier, folds, weights and tuning grid; only the features differ):
  b1          : raw detector score, no fitting
  b2          : temperature scaling of the raw score, p = sigmoid(logit(score) / T), T > 0 fitted by
                (condition-balanced) log-loss on the outer-training folds; preserves the ranking of b1
  b4          : MetaDetect - 46 MetaDetect features (runs/features/meta_<split>.csv)
  b6          : global image quality only - g_blur, g_noise, g_contrast (runs/features/quality_<split>.csv)
  meta_global : MetaDetect + global quality (E3 middle step)
  qarl        : MetaDetect + global quality + local ring contrast (l_diff, l_absdiff)

Protocol
  - Fitted separately for each detector seed (42, 123, 2026), on all 16 conditions of that seed.
  - Outer 5-fold CV grouped by ORIGINAL image: an image's clean copy and its 15 corrupted copies are
    always in the same fold. The fold assignment is fixed (seed 0) and shared by all methods and seeds.
  - Condition-balanced sample weights: every condition gets the same total weight in training, matching
    the evaluation (equal average over the 16 conditions). Without them, impulse noise (63 % of all
    incorrect detections) dominated training (run 1, 2026-12-08).
  - Inner tuning: grouped 3-fold CV on the outer-training part only, same grid for every method
    (max_depth, learning_rate, min_samples_leaf; max_iter 400), selected by the equal average of the
    per-condition AUROC.
  - Every detection gets an out-of-fold probability of being correct.

Output
  runs/reliability/oof_<method>_<split>.csv  out-of-fold predictions per learned method (reused if present)
  runs/reliability/oof_<split>.csv           all methods side by side
  runs/reliability/auroc_<split>.csv         AUROC per method, seed and condition

Usage:
  py src/reliability.py                        # fits only methods without a saved oof file
  py src/reliability.py --methods qarl --overwrite
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from paths import PRECISIONS, run_dirs

FEATURES = Path("runs/features")
OUT = Path("runs/reliability")
KEYS = ["image", "condition", "seed", "det_id", "label"]
N_OUTER, N_INNER, FOLD_SEED = 5, 3, 0
GRID = {"max_depth": [2, 3, 4], "learning_rate": [0.02, 0.05, 0.1], "min_samples_leaf": [20, 50]}
MAX_ITER = 400


def folds_by_image(images, n, seed):
    """Deterministic image -> fold map."""
    uniq = np.array(sorted(set(images)))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return dict(zip(uniq[perm], np.arange(len(uniq)) % n))


def make_model(params):
    return HistGradientBoostingClassifier(max_iter=MAX_ITER, random_state=0, **params)


def balanced_weights(cond):
    """Each condition gets the same total weight; mean weight is 1."""
    vals, inv, counts = np.unique(cond, return_inverse=True, return_counts=True)
    return (len(cond) / (len(vals) * counts))[inv]


def cond_auroc(y, p, cond):
    """Equal average of the per-condition AUROC (conditions with one class only are skipped)."""
    aucs = [roc_auc_score(y[cond == c], p[cond == c]) for c in np.unique(cond) if len(set(y[cond == c])) == 2]
    return float(np.mean(aucs))


def tune(X, y, groups, cond):
    """Pick the grid point with the best mean (condition-averaged) AUROC over grouped inner folds."""
    fmap = folds_by_image(groups, N_INNER, FOLD_SEED + 1)
    inner = np.array([fmap[g] for g in groups])
    best, best_auc = None, -1
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values))
        aucs = []
        for k in range(N_INNER):
            tr, va = inner != k, inner == k
            m = make_model(params).fit(X[tr], y[tr], sample_weight=balanced_weights(cond[tr]))
            aucs.append(cond_auroc(y[va], m.predict_proba(X[va])[:, 1], cond[va]))
        if np.mean(aucs) > best_auc:
            best, best_auc = params, np.mean(aucs)
    return best


def fit_oof(df, feats, outer):
    """Out-of-fold probabilities for one seed's detections."""
    X, y, g = df[feats].to_numpy(float), df["label"].to_numpy(int), df["image"].to_numpy()
    c = df["condition"].to_numpy()
    p = np.zeros(len(df))
    for k in range(N_OUTER):
        tr, te = outer != k, outer == k
        params = tune(X[tr], y[tr], g[tr], c[tr])
        m = make_model(params).fit(X[tr], y[tr], sample_weight=balanced_weights(c[tr]))
        p[te] = m.predict_proba(X[te])[:, 1]
        print(f"    fold {k}: {params}", flush=True)
    return p


GLOBAL = ["g_blur", "g_noise", "g_contrast"]
LOCAL = ["l_diff", "l_absdiff"]
LEARNED = ["b2", "b4", "b6", "meta_global", "qarl"]


def fit_b2(df, outer):
    """Out-of-fold temperature scaling of the raw score."""
    s = df["score"].clip(1e-6, 1 - 1e-6).to_numpy()
    z, y, c = np.log(s / (1 - s)), df["label"].to_numpy(float), df["condition"].to_numpy()
    p = np.zeros(len(df))
    for k in range(N_OUTER):
        tr, te = outer != k, outer == k
        w = balanced_weights(c[tr])

        def nll(log_t):
            q = 1 / (1 + np.exp(-z[tr] / np.exp(log_t)))
            q = np.clip(q, 1e-9, 1 - 1e-9)
            return -(w * (y[tr] * np.log(q) + (1 - y[tr]) * np.log(1 - q))).mean()

        t = np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x)
        p[te] = 1 / (1 + np.exp(-z[te] / t))
        print(f"    fold {k}: T = {t:.3f}", flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--methods", nargs="+", default=LEARNED, choices=LEARNED)
    ap.add_argument("--overwrite", action="store_true", help="refit methods even if their oof file exists")
    ap.add_argument("--run", "--precision", dest="precision", default="fp32", choices=PRECISIONS,
                    help="fp32 = main analysis; int8 = Pi INT8 detections (E4); e8_* = sensitivity runs (E8)")
    a = ap.parse_args()
    global FEATURES, OUT
    FEATURES = run_dirs(a.precision)["features"]
    OUT = run_dirs(a.precision)["reliability"]

    meta = pd.read_csv(FEATURES / f"meta_{a.split}.csv")
    meta_feats = [c for c in meta.columns if c not in KEYS]
    qpath = FEATURES / f"quality_{a.split}.csv"
    if qpath.exists():
        meta = meta.merge(pd.read_csv(qpath), on=KEYS, how="left", validate="one_to_one")
        assert meta[GLOBAL + LOCAL].notna().all().all(), "quality features missing for some detections"
    feature_sets = {"b2": ["score"], "b4": meta_feats, "b6": GLOBAL, "meta_global": meta_feats + GLOBAL,
                    "qarl": meta_feats + GLOBAL + LOCAL}
    fold_of = folds_by_image(meta["image"], N_OUTER, FOLD_SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    oof = meta[KEYS].copy()
    oof["fold"] = oof["image"].map(fold_of)
    oof["b1"] = meta["score"]
    methods = ["b1"]
    for m in LEARNED:
        path = OUT / f"oof_{m}_{a.split}.csv"
        if m in a.methods and (a.overwrite or not path.exists()):
            if not set(feature_sets[m]) <= set(meta.columns):
                print(f"skip {m}: features not available (run src/quality.py)"); continue
            parts = []
            for seed, df in meta.groupby("seed"):
                df = df.reset_index(drop=True)
                print(f"{m} | seed {seed}: {len(df)} detections, {len(feature_sets[m])} features", flush=True)
                res = df[KEYS].copy()
                res["fold"] = df["image"].map(fold_of)
                outer = res["fold"].to_numpy()
                res["p"] = fit_b2(df, outer) if m == "b2" else fit_oof(df, feature_sets[m], outer)
                parts.append(res)
            pd.concat(parts, ignore_index=True).to_csv(path, index=False)
        if path.exists():
            p = pd.read_csv(path)[KEYS + ["p"]].rename(columns={"p": m})
            oof = oof.merge(p, on=KEYS, how="left", validate="one_to_one")
            methods.append(m)
    oof.to_csv(OUT / f"oof_{a.split}.csv", index=False)

    rows = []
    for (seed, cond), d in oof.groupby(["seed", "condition"]):
        for m in methods:
            auc = roc_auc_score(d["label"], d[m]) if d["label"].nunique() == 2 else np.nan
            rows.append({"seed": seed, "condition": cond, "method": m, "auroc": auc,
                         "n": len(d), "n_incorrect": int((d["label"] == 0).sum())})
    auc = pd.DataFrame(rows)
    auc.to_csv(OUT / f"auroc_{a.split}.csv", index=False)

    # mean over seeds per condition, then the proposal's summary: equal average over the 16 conditions
    tab = auc.pivot_table(index="condition", columns="method", values="auroc", aggfunc="mean")[methods]
    if "qarl" in methods and "b4" in methods:
        tab["qarl-b4"] = tab["qarl"] - tab["b4"]
    order = ["clean"] + sorted(c for c in tab.index if c != "clean")
    print("\nAUROC, mean over 3 seeds")
    print(tab.loc[order].round(3).to_string())
    per_seed = auc.groupby(["seed", "method"])["auroc"].mean().unstack()[methods]
    print("\nequal average over 16 conditions, per seed")
    print(per_seed.round(3).to_string())
    print("\nmean over seeds: " + ", ".join(f"{m} {per_seed[m].mean():.3f} ± {per_seed[m].std():.3f}" for m in methods))
    print(f"-> {OUT / f'oof_{a.split}.csv'}\n-> {OUT / f'auroc_{a.split}.csv'}")


if __name__ == "__main__":
    main()
