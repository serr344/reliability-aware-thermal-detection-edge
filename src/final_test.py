"""Final test run (proposal Sec. 6.4-6.5, 9; frozen protocol in docs/PROGRESS.md, 2026-12-17).

1. Final reliability models: for every method (b2, b4, b6, meta_global, qarl) and detector seed, tuned with the
   same grouped inner 3-fold CV and grid as reliability.py on ALL val detections of that seed, fitted once on all
   of them (condition-balanced weights) and applied to the test detections of the same seed. b2 = one temperature
   fitted on all val detections; b1 = raw score. No test image is used for fitting, tuning or thresholds.
   -> runs/reliability/oof_test.csv  (same columns as oof_val.csv, fold = -1, so stats.py / dece.py /
      daynight.py run unchanged with --split test; the name is kept for compatibility, these are NOT out-of-fold)
   -> runs/reliability/final_params_test.json  (chosen hyperparameters / temperatures)
2. Three-level labels: tau_high / tau_low per method and seed chosen on the val out-of-fold predictions
   (oof_val.csv, all folds pooled, condition-balanced, thresholds.choose) and applied to the test predictions.
   Minimum-support rule: a label is active only if its val group has >= 100 detections (per method and seed),
   otherwise it is disabled (reliable: tau_high = +inf; unreliable: tau_low = -inf).
   -> runs/reliability/labels_test.csv, thresholds_test.csv, threshold_metrics_test.csv (suffix _t95 for 0.95)

Usage:
  py src/final_test.py                       # fit final models (once) + labels with the 90 % target
  py src/final_test.py --target-high 0.95    # labels with the secondary 95 % target (reuses the fitted predictions)
  py src/final_test.py --split val           # code check only: refits on val, applies to val, writes *_check_val*
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import thresholds as th
from paths import run_dirs
from reliability import GLOBAL, KEYS, LOCAL, balanced_weights, make_model, tune

METHODS = ["b2", "b4", "b6", "meta_global", "qarl"]
MIN_SUPPORT = 100


def load(features, split):
    meta = pd.read_csv(features / f"meta_{split}.csv")
    q = pd.read_csv(features / f"quality_{split}.csv")
    df = meta.merge(q, on=KEYS, how="left", validate="one_to_one")
    assert df[GLOBAL + LOCAL].notna().all().all(), f"quality features missing in {split}"
    return df, [c for c in meta.columns if c not in KEYS]


def fit_temperature(score, y, cond):
    s = np.clip(score, 1e-6, 1 - 1e-6)
    z, w = np.log(s / (1 - s)), balanced_weights(cond)

    def nll(log_t):
        q = np.clip(1 / (1 + np.exp(-z / np.exp(log_t))), 1e-9, 1 - 1e-9)
        return -(w * (y * np.log(q) + (1 - y) * np.log(1 - q))).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def fit_predict(val, test, meta_feats, test_split):
    sets = {"b4": meta_feats, "b6": GLOBAL, "meta_global": meta_feats + GLOBAL, "qarl": meta_feats + GLOBAL + LOCAL}
    out = test[KEYS].copy()
    out["fold"] = -1
    out["b1"] = test["score"]
    for m in METHODS:
        out[m] = np.nan
    params = {}
    for seed in sorted(val["seed"].unique()):
        v = val[val["seed"] == seed].reset_index(drop=True)
        te = (test["seed"] == seed).to_numpy()
        y, g, c = v["label"].to_numpy(int), v["image"].to_numpy(), v["condition"].to_numpy()
        t = fit_temperature(v["score"].to_numpy(), y.astype(float), c)
        s = np.clip(test.loc[te, "score"].to_numpy(), 1e-6, 1 - 1e-6)
        out.loc[te, "b2"] = 1 / (1 + np.exp(-np.log(s / (1 - s)) / t))
        params[f"b2_s{seed}"] = {"T": t}
        print(f"seed {seed} b2: T = {t:.3f}", flush=True)
        for m, cols in sets.items():
            X = v[cols].to_numpy(float)
            p = tune(X, y, g, c)
            model = make_model(p).fit(X, y, sample_weight=balanced_weights(c))
            out.loc[te, m] = model.predict_proba(test.loc[te, cols].to_numpy(float))[:, 1]
            params[f"{m}_s{seed}"] = p
            print(f"seed {seed} {m:<12}: {len(v)} val detections -> {int(te.sum())} {test_split} detections, {p}",
                  flush=True)
    assert out[METHODS].notna().all().all()
    return out, params


def labels(oof_val, pred, target_high, split):
    th.TARGET_HIGH = target_high
    methods = ["b1", "b4", "b6", "meta_global", "qarl"]   # b2 has the same ranking (and labels) as b1
    lab = pred[KEYS].copy()
    trows = []
    for m in methods:
        out = np.empty(len(pred), dtype=object)
        for seed in sorted(pred["seed"].unique()):
            v = oof_val[oof_val["seed"] == seed]
            pv, yv = v[m].to_numpy(), v["label"].to_numpy(float)
            t_hi, t_lo = th.choose(pv, yv, th.balanced_weights(v["condition"].to_numpy()))
            n_rel, n_unr = int((pv >= t_hi).sum()), int((pv < t_lo).sum())
            rel_on, unr_on = n_rel >= MIN_SUPPORT, n_unr >= MIN_SUPPORT
            t_hi_used = t_hi if rel_on else np.inf
            t_lo_used = t_lo if unr_on else -np.inf
            te = (pred["seed"] == seed).to_numpy()
            p = pred[m].to_numpy()[te]
            out[te] = np.where(p >= t_hi_used, "reliable", np.where(p < t_lo_used, "unreliable", "uncertain"))
            trows.append({"method": m, "seed": seed, "tau_high": t_hi, "tau_low": t_lo, "val_n_reliable": n_rel,
                          "val_n_unreliable": n_unr, "reliable_active": rel_on, "unreliable_active": unr_on})
        lab[m] = out
    return lab, pd.DataFrame(trows), methods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", help="evaluation split (test; val only for code checks)")
    ap.add_argument("--target-high", type=float, default=0.90)
    ap.add_argument("--overwrite", action="store_true", help="refit the final models even if predictions exist")
    a = ap.parse_args()
    d = run_dirs("fp32")
    rel = d["reliability"]
    # A val run is only a code check: every output gets the tag "check_val", so no val result is overwritten.
    tag = a.split if a.split != "val" else "check_val"
    pred_path = rel / (f"oof_{a.split}.csv" if a.split != "val" else "final_check_val.csv")

    if a.overwrite or not pred_path.exists():
        val, meta_feats = load(d["features"], "val")
        test, _ = load(d["features"], a.split)
        pred, params = fit_predict(val, test, meta_feats, a.split)
        pred.to_csv(pred_path, index=False)
        (rel / f"final_params_{tag}.json").write_text(json.dumps(params, indent=1))
        print(f"-> {pred_path}")
    pred = pd.read_csv(pred_path)

    oof_val = pd.read_csv(rel / "oof_val.csv")
    lab, thr, methods = labels(oof_val, pred, a.target_high, a.split)
    sfx = "" if abs(a.target_high - 0.90) < 1e-9 else f"_t{round(a.target_high * 100)}"
    lab.to_csv(rel / f"labels_{tag}{sfx}.csv", index=False)
    thr.to_csv(rel / f"thresholds_{tag}{sfx}.csv", index=False)

    print(f"\nthresholds from val out-of-fold predictions (target reliable >= {a.target_high:.0%}, unreliable >= 80 %), "
          f"minimum support {MIN_SUPPORT} val detections")
    print(thr.round(4).to_string(index=False))

    rows = []
    for (seed, cond), g in lab.groupby(["seed", "condition"]):
        yc = g["label"].to_numpy()
        for m in methods:
            L = g[m].to_numpy()
            rel_, unr = L == "reliable", L == "unreliable"
            rows.append({"seed": seed, "condition": cond, "method": m,
                         "rel_precision": yc[rel_].mean() if rel_.any() else np.nan, "rel_coverage": rel_.mean(),
                         "unrel_incorrect": (1 - yc[unr]).mean() if unr.any() else np.nan,
                         "incorrect_captured": unr[yc == 0].mean() if (yc == 0).any() else np.nan,
                         "share_uncertain": (L == "uncertain").mean(), "share_unreliable": unr.mean(),
                         "n": len(L), "n_reliable": int(rel_.sum()), "n_uncertain": int((L == "uncertain").sum()),
                         "n_unreliable": int(unr.sum())})
    r = pd.DataFrame(rows)
    r.to_csv(rel / f"threshold_metrics_{tag}{sfx}.csv", index=False)
    cols = ["rel_precision", "rel_coverage", "unrel_incorrect", "incorrect_captured", "share_uncertain", "share_unreliable"]
    summ = r.groupby(["seed", "method"])[cols].mean().groupby("method").agg(["mean", "std"]).loc[methods]
    print(f"\n{a.split}: equal average over 16 conditions, mean (sd) over seeds")
    print(f"{'method':<12}" + "".join(f"{c:>21}" for c in cols))
    for m in methods:
        print(f"{m:<12}" + "".join(f"{summ.loc[m, (c, 'mean')]:>14.3f} ({summ.loc[m, (c, 'std')]:.3f})" for c in cols))
    cnt = r.groupby("method")[["n", "n_reliable", "n_uncertain", "n_unreliable"]].sum().loc[methods]
    print("\nlabel counts (all seeds and conditions)")
    print(cnt.to_string())
    print(f"\n-> {rel / f'labels_{tag}{sfx}.csv'}\n-> {rel / f'threshold_metrics_{tag}{sfx}.csv'}")


if __name__ == "__main__":
    main()
