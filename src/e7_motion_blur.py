"""E7: motion blur held out from reliability fitting, tuning, calibration and thresholds (proposal Sec. 9).

Question: does the reliability layer still work on a degradation it has never seen?

Protocol (same as the main models, src/reliability.py, except for the training data):
  - per detector seed, the same outer 5 folds grouped by original image (fixed map, seed 0)
  - for outer fold k, the model is tuned (inner grouped 3-fold CV) and fitted ONLY on the detections of the
    other four folds from the 13 conditions without motion blur (clean + 4 corruptions x 3 levels);
    B2's temperature is fitted on the same data
  - the model then predicts every detection of fold k, including its motion-blur copies
  - thresholds tau_high / tau_low for fold k are chosen on the other folds' out-of-fold predictions of the
    13 non-motion-blur conditions only, then applied to fold k
  - so no motion-blur image ever influences a model, a hyperparameter, a temperature or a threshold

Evaluation on the 3 motion-blur conditions (equal average over mild / moderate / severe, mean over seeds):
  AUROC, ECE and the three-level label metrics, for the held-out models (E7) and, for reference, for the
  main models that saw motion blur in training (runs/reliability/oof_val.csv, labels_val.csv).
  Paired group bootstrap (2,000 resamples of original images, descriptive) for
  QARL - B4 under E7, and E7 - main for B4 and QARL (the cost of not seeing motion blur).

Output
  runs/reliability/e7/oof_<method>_<split>.csv  held-out predictions (reused if present)
  runs/reliability/e7/summary_<split>.csv       per method, seed, condition, setting: AUROC, ECE, labels
Usage
  py src/e7_motion_blur.py                        # fits methods without a saved file, then evaluates
  py src/e7_motion_blur.py --methods qarl --overwrite
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from reliability import (FEATURES, GLOBAL, KEYS, LOCAL, N_OUTER, FOLD_SEED, balanced_weights,
                         folds_by_image, make_model, tune)
from stats import auc_from_idx, ece
from thresholds import choose

MAIN = Path("runs/reliability")
OUT = MAIN / "e7"
HELD_OUT = "motion_blur"
LEARNED = ["b2", "b4", "meta_global", "qarl"]
N_BOOT, SEED = 2000, 0


def fit_heldout(df, feats, outer, seen):
    """Predictions for all detections; each fold's model never sees fold k nor any unseen condition."""
    p = np.zeros(len(df))
    if feats == ["score"]:                                 # B2: temperature scaling
        s = df["score"].clip(1e-6, 1 - 1e-6).to_numpy()
        z, y = np.log(s / (1 - s)), df["label"].to_numpy(float)
    else:
        X, y = df[feats].to_numpy(float), df["label"].to_numpy(int)
    g, c = df["image"].to_numpy(), df["condition"].to_numpy()
    for k in range(N_OUTER):
        tr, te = (outer != k) & seen, outer == k
        w = balanced_weights(c[tr])
        if feats == ["score"]:
            def nll(log_t):
                q = np.clip(1 / (1 + np.exp(-z[tr] / np.exp(log_t))), 1e-9, 1 - 1e-9)
                return -(w * (y[tr] * np.log(q) + (1 - y[tr]) * np.log(1 - q))).mean()
            t = np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x)
            p[te] = 1 / (1 + np.exp(-z[te] / t))
            print(f"    fold {k}: T = {t:.3f}", flush=True)
        else:
            params = tune(X[tr], y[tr], g[tr], c[tr])
            m = make_model(params).fit(X[tr], y[tr], sample_weight=w)
            p[te] = m.predict_proba(X[te])[:, 1]
            print(f"    fold {k}: {params}", flush=True)
    return p


def label(p, y, cond, fold, seen):
    """Three-level labels; thresholds for fold k chosen on the other folds' seen-condition predictions."""
    out = np.empty(len(p), dtype=object)
    for k in np.unique(fold):
        tr, te = (fold != k) & seen, fold == k
        th, tl = choose(p[tr], y[tr], balanced_weights(cond[tr]))
        out[te] = np.where(p[te] >= th, "reliable", np.where(p[te] < tl, "unreliable", "uncertain"))
    return out


def label_metrics(L, y):
    rel, unr = L == "reliable", L == "unreliable"
    return {"rel_precision": y[rel].mean() if rel.any() else np.nan, "rel_coverage": rel.mean(),
            "unrel_incorrect": (1 - y[unr]).mean() if unr.any() else np.nan,
            "incorrect_captured": unr[y == 0].mean() if (y == 0).any() else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--methods", nargs="+", default=LEARNED, choices=LEARNED)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()

    # ---------------- fitting (cached)
    meta = pd.read_csv(FEATURES / f"meta_{a.split}.csv")
    meta_feats = [c for c in meta.columns if c not in KEYS]
    meta = meta.merge(pd.read_csv(FEATURES / f"quality_{a.split}.csv"), on=KEYS, how="left",
                      validate="one_to_one")
    feature_sets = {"b2": ["score"], "b4": meta_feats, "meta_global": meta_feats + GLOBAL,
                    "qarl": meta_feats + GLOBAL + LOCAL}
    fold_of = folds_by_image(meta["image"], N_OUTER, FOLD_SEED)        # same map as the main models
    OUT.mkdir(parents=True, exist_ok=True)
    for m in LEARNED:
        path = OUT / f"oof_{m}_{a.split}.csv"
        if m in a.methods and (a.overwrite or not path.exists()):
            parts = []
            for seed, df in meta.groupby("seed"):
                df = df.reset_index(drop=True)
                seen = ~df["condition"].str.startswith(HELD_OUT).to_numpy()
                print(f"E7 {m} | seed {seed}: trained on {seen.sum()} detections without {HELD_OUT}, "
                      f"{len(feature_sets[m])} features", flush=True)
                res = df[KEYS].copy()
                res["fold"] = df["image"].map(fold_of)
                res["p"] = fit_heldout(df, feature_sets[m], res["fold"].to_numpy(), seen)
                parts.append(res)
            pd.concat(parts, ignore_index=True).to_csv(path, index=False)

    # ---------------- evaluation on motion blur
    main_oof = pd.read_csv(MAIN / f"oof_{a.split}.csv")
    df = main_oof[KEYS + ["fold", "b1"]].copy()
    methods = ["b1"] + [m for m in LEARNED if (OUT / f"oof_{m}_{a.split}.csv").exists()]
    for m in methods[1:]:
        e7 = pd.read_csv(OUT / f"oof_{m}_{a.split}.csv")[KEYS + ["p"]].rename(columns={"p": f"{m}_e7"})
        df = df.merge(e7, on=KEYS, how="left", validate="one_to_one")
        df[f"{m}_main"] = main_oof[m].to_numpy()
    df["b1_e7"] = df["b1_main"] = df["b1"]                # the raw score needs no fitting
    y = df["label"].to_numpy(float)
    cond, fold = df["condition"].to_numpy(), df["fold"].to_numpy()
    seen = ~df["condition"].str.startswith(HELD_OUT).to_numpy()
    cols = [f"{m}_{s}" for m in methods for s in ["e7", "main"]]

    # labels: E7 thresholds use only seen conditions; main thresholds use all conditions (as in thresholds.py)
    labels = {}
    for c in cols:
        L = np.empty(len(df), dtype=object)
        for seed in df["seed"].unique():
            sd = (df["seed"] == seed).to_numpy()
            ok = seen if c.endswith("_e7") else np.ones(len(df), bool)
            L[sd] = label(df[c].to_numpy()[sd], y[sd], cond[sd], fold[sd], ok[sd])
        labels[c] = L

    mb = sorted(c for c in df["condition"].unique() if c.startswith(HELD_OUT))
    rows = []
    for seed in sorted(df["seed"].unique()):
        for cnd in mb:
            ix = np.flatnonzero(((df["seed"] == seed) & (df["condition"] == cnd)).to_numpy())
            for c in cols:
                p = df[c].to_numpy()[ix]
                u, inv = np.unique(p, return_inverse=True)
                m, setting = c.rsplit("_", 1)
                rows.append({"method": m, "setting": setting, "seed": seed, "condition": cnd,
                             "auroc": auc_from_idx(inv, len(u), y[ix].astype(bool), np.ones(len(ix))),
                             "ece": ece(p, y[ix]), **label_metrics(labels[c][ix], y[ix])})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"summary_{a.split}.csv", index=False)

    print(f"\nE7 evaluated on {', '.join(mb)} (equal average over the 3 levels, mean over seeds)")
    print("  e7   = fitted, tuned and thresholded WITHOUT motion blur")
    print("  main = main models (motion blur seen in training), for reference\n")
    metr = ["auroc", "ece", "rel_precision", "rel_coverage", "unrel_incorrect", "incorrect_captured"]
    s = r.groupby(["method", "setting", "seed"])[metr].mean().groupby(["method", "setting"]).mean()
    print(s.loc[[(m, st) for m in methods for st in ["e7", "main"]]].round(3).to_string())
    print("\nper level, E7 (AUROC | ECE | reliable precision)")
    lv = r[r.setting == "e7"].groupby(["condition", "method"])[["auroc", "ece", "rel_precision"]].mean()
    print(lv.unstack("method").round(3).to_string())

    # ---------------- paired group bootstrap on motion blur detections
    d = df[~seen].reset_index(drop=True)
    yd = d["label"].to_numpy().astype(bool)
    images = np.array(sorted(d["image"].unique()))
    img_idx = np.searchsorted(images, d["image"].to_numpy())
    groups = [(sd, np.flatnonzero(((d["seed"] == sd) & (d["condition"] == cnd)).to_numpy()))
              for sd in sorted(d["seed"].unique()) for cnd in mb]
    need = [c for c in ["b4_e7", "qarl_e7", "b4_main", "qarl_main"] if c in d.columns]
    lev = {c: [np.unique(d[c].to_numpy()[ix], return_inverse=True) for _, ix in groups] for c in need}
    seeds = sorted(d["seed"].unique())

    def summ(w):
        o = {}
        for c in need:
            pa, pe = {sd: [] for sd in seeds}, {sd: [] for sd in seeds}
            for (sd, ix), (u, inv) in zip(groups, lev[c]):
                pa[sd].append(auc_from_idx(inv, len(u), yd[ix], w[ix]))
                pe[sd].append(ece(d[c].to_numpy()[ix], yd[ix].astype(float), w=w[ix]))
            o[("auroc", c)] = np.mean([np.nanmean(v) for v in pa.values()])
            o[("ece", c)] = np.mean([np.nanmean(v) for v in pe.values()])
        return o

    pairs = [(mt, x, z) for mt in ["auroc", "ece"] for x, z in
             [("qarl_e7", "b4_e7"), ("b4_e7", "b4_main"), ("qarl_e7", "qarl_main")] if x in need and z in need]
    point = summ(np.ones(len(d)))
    rng = np.random.default_rng(SEED)
    boot = {p: [] for p in pairs}
    for i in range(a.n_boot):
        wi = rng.multinomial(len(images), np.full(len(images), 1 / len(images))).astype(float)
        b = summ(wi[img_idx])
        for p in pairs:
            boot[p].append(b[(p[0], p[1])] - b[(p[0], p[2])])
        if (i + 1) % 500 == 0:
            print(f"  bootstrap {i + 1}/{a.n_boot}", flush=True)
    print(f"\npaired group bootstrap ({a.n_boot} resamples of {len(images)} original images), motion blur only")
    for p in pairs:
        lo, hi = np.nanpercentile(boot[p], [2.5, 97.5])
        print(f"  {p[0].upper():<5} {p[1]:>9} - {p[2]:<9}: {point[(p[0], p[1])] - point[(p[0], p[2])]:+.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]")
    print(f"-> {OUT / f'summary_{a.split}.csv'}")


if __name__ == "__main__":
    main()
