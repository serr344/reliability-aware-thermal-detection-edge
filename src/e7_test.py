"""E7 on the test split: motion blur held out from fitting, tuning, calibration and thresholds (Sec. 9).

Same rule as src/e7_motion_blur.py (val, out-of-fold) and src/final_test.py (test):
  - per detector seed and method (B2, B4, MetaDetect + global, QARL), tuned (grouped inner 3-fold CV, same grid)
    and fitted once on ALL val detections of the 13 conditions without motion blur; B2's temperature likewise
  - applied to the test detections of the same seed (all 16 conditions)
  - tau_high / tau_low per method and seed from the E7 val out-of-fold predictions of the 13 seen conditions
    (runs/reliability/e7/oof_<method>_val.csv, all folds pooled), minimum support 100 val detections (as final_test.py)
  - no motion-blur image (val or test) influences a model, a hyperparameter, a temperature or a threshold
Evaluation on the 3 test motion-blur conditions (equal average over mild / moderate / severe, mean over seeds):
AUROC, ECE and label metrics for E7 and, for reference, for the main final models (runs/reliability/oof_test.csv,
labels_test.csv), which saw motion blur in val. Paired group bootstrap (2,000 resamples of original test images,
descriptive): QARL - B4 under E7, and E7 - main for B4 and QARL.

Output: runs/reliability/e7/pred_test.csv (E7 predictions on test, reused if present), runs/reliability/e7/summary_test.csv
Usage : py src/e7_test.py
"""
import argparse

import numpy as np
import pandas as pd

import thresholds as th
from e7_motion_blur import HELD_OUT, OUT, label_metrics
from final_test import MIN_SUPPORT, fit_temperature, load
from paths import run_dirs
from reliability import GLOBAL, KEYS, LOCAL, balanced_weights, make_model, tune
from stats import auc_from_idx, ece

LEARNED = ["b2", "b4", "meta_global", "qarl"]
N_BOOT, SEED = 2000, 0


def fit_predict(val, test, meta_feats):
    sets = {"b4": meta_feats, "meta_global": meta_feats + GLOBAL, "qarl": meta_feats + GLOBAL + LOCAL}
    out = test[KEYS].copy()
    out["b1"] = test["score"]
    for seed in sorted(val["seed"].unique()):
        v = val[(val["seed"] == seed) & ~val["condition"].str.startswith(HELD_OUT)].reset_index(drop=True)
        te = (test["seed"] == seed).to_numpy()
        y, g, c = v["label"].to_numpy(int), v["image"].to_numpy(), v["condition"].to_numpy()
        t = fit_temperature(v["score"].to_numpy(), y.astype(float), c)
        s = np.clip(test.loc[te, "score"].to_numpy(), 1e-6, 1 - 1e-6)
        out.loc[te, "b2"] = 1 / (1 + np.exp(-np.log(s / (1 - s)) / t))
        print(f"E7 seed {seed} b2: T = {t:.3f} ({len(v)} val detections without {HELD_OUT})", flush=True)
        for m, cols in sets.items():
            X = v[cols].to_numpy(float)
            p = tune(X, y, g, c)
            model = make_model(p).fit(X, y, sample_weight=balanced_weights(c))
            out.loc[te, m] = model.predict_proba(test.loc[te, cols].to_numpy(float))[:, 1]
            print(f"E7 seed {seed} {m:<12}: {p}", flush=True)
    assert out[LEARNED].notna().all().all()
    return out


def e7_thresholds(methods):
    """Per method and seed: thresholds from the E7 val OOF predictions of the seen conditions, min support."""
    main_val = pd.read_csv(run_dirs("fp32")["reliability"] / "oof_val.csv")
    thr = {}
    for m in methods:
        if m == "b1":
            v = main_val[KEYS + ["b1"]].rename(columns={"b1": "p"})
        else:
            v = pd.read_csv(OUT / f"oof_{m}_val.csv")
        v = v[~v["condition"].str.startswith(HELD_OUT)]
        for seed, g in v.groupby("seed"):
            p, y = g["p"].to_numpy(), g["label"].to_numpy(float)
            hi, lo = th.choose(p, y, th.balanced_weights(g["condition"].to_numpy()))
            n_rel, n_unr = int((p >= hi).sum()), int((p < lo).sum())
            thr[(m, seed)] = (hi if n_rel >= MIN_SUPPORT else np.inf, lo if n_unr >= MIN_SUPPORT else -np.inf,
                              n_rel, n_unr)
    return thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    rel = run_dirs("fp32")["reliability"]
    pred_path = OUT / "pred_test.csv"
    if a.overwrite or not pred_path.exists():
        val, meta_feats = load(run_dirs("fp32")["features"], "val")
        test, _ = load(run_dirs("fp32")["features"], "test")
        fit_predict(val, test, meta_feats).to_csv(pred_path, index=False)
        print(f"-> {pred_path}")
    e7 = pd.read_csv(pred_path)
    main_p = pd.read_csv(rel / "oof_test.csv")
    main_l = pd.read_csv(rel / "labels_test.csv")
    df = main_p[KEYS + ["b1"]].copy()
    for m in LEARNED:
        df[f"{m}_main"] = main_p[m].to_numpy()
    df = df.merge(e7[KEYS + LEARNED].rename(columns={m: f"{m}_e7" for m in LEARNED}), on=KEYS, how="left",
                  validate="one_to_one")
    assert (main_l[KEYS].to_numpy() == df[KEYS].to_numpy()).all()
    df["b1_e7"] = df["b1_main"] = df["b1"]
    methods = ["b1"] + LEARNED
    y = df["label"].to_numpy(float)

    # labels: E7 thresholds from E7 val OOF (seen conditions); main labels as written by final_test.py
    thr = e7_thresholds([m for m in methods if m != "b2"])
    labels = {}
    for m in methods:
        if m == "b2":
            continue                                       # same ranking (and labels) as b1
        L = np.empty(len(df), dtype=object)
        for seed in df["seed"].unique():
            sd = (df["seed"] == seed).to_numpy()
            hi, lo, _, _ = thr[(m, seed)]
            p = df[f"{m}_e7"].to_numpy()[sd]
            L[sd] = np.where(p >= hi, "reliable", np.where(p < lo, "unreliable", "uncertain"))
        labels[f"{m}_e7"] = L
        labels[f"{m}_main"] = main_l[m].to_numpy()
    print("\nE7 thresholds (val OOF without motion blur, min support 100): method seed tau_high tau_low n_rel n_unr")
    for (m, s), (hi, lo, nr, nu) in sorted(thr.items()):
        print(f"  {m:<12}{s:>6}{hi:>10.4f}{lo:>10.4f}{nr:>7}{nu:>7}")

    mb = sorted(c for c in df["condition"].unique() if c.startswith(HELD_OUT))
    cols = [f"{m}_{s}" for m in methods for s in ["e7", "main"]]
    rows = []
    for seed in sorted(df["seed"].unique()):
        for cnd in mb:
            ix = np.flatnonzero(((df["seed"] == seed) & (df["condition"] == cnd)).to_numpy())
            for c in cols:
                p = df[c].to_numpy()[ix]
                u, inv = np.unique(p, return_inverse=True)
                m, setting = c.rsplit("_", 1)
                lm = label_metrics(labels[c][ix], y[ix]) if c in labels else {}
                rows.append({"method": m, "setting": setting, "seed": seed, "condition": cnd, "n": len(ix),
                             "auroc": auc_from_idx(inv, len(u), y[ix].astype(bool), np.ones(len(ix))),
                             "ece": ece(p, y[ix]), **lm})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "summary_test.csv", index=False)

    print(f"\nE7 on TEST {', '.join(mb)} (equal average over the 3 levels, mean over seeds)")
    print("  e7   = fitted, tuned, calibrated and thresholded on val WITHOUT motion blur")
    print("  main = final test models (motion blur seen in val), for reference\n")
    metr = ["auroc", "ece", "rel_precision", "rel_coverage", "unrel_incorrect", "incorrect_captured"]
    s = r.groupby(["method", "setting", "seed"])[metr].mean().groupby(["method", "setting"]).mean()
    print(s.loc[[(m, st) for m in methods for st in ["e7", "main"]]].round(3).to_string())
    print("\nper level, E7 (AUROC | ECE | reliable precision)")
    lv = r[r.setting == "e7"].groupby(["condition", "method"])[["auroc", "ece", "rel_precision"]].mean()
    print(lv.unstack("method").round(3).to_string())

    d = df[df["condition"].str.startswith(HELD_OUT)].reset_index(drop=True)
    yd = d["label"].to_numpy().astype(bool)
    images = np.array(sorted(d["image"].unique()))
    img_idx = np.searchsorted(images, d["image"].to_numpy())
    seeds = sorted(d["seed"].unique())
    groups = [(sd, np.flatnonzero(((d["seed"] == sd) & (d["condition"] == cnd)).to_numpy())) for sd in seeds for cnd in mb]
    need = ["b4_e7", "qarl_e7", "b4_main", "qarl_main"]
    lev = {c: [np.unique(d[c].to_numpy()[ix], return_inverse=True) for _, ix in groups] for c in need}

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

    pairs = [(mt, x, z) for mt in ["auroc", "ece"]
             for x, z in [("qarl_e7", "b4_e7"), ("b4_e7", "b4_main"), ("qarl_e7", "qarl_main")]]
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
    print(f"\npaired group bootstrap ({a.n_boot} resamples of {len(images)} original test images), motion blur only")
    for p in pairs:
        lo, hi = np.nanpercentile(boot[p], [2.5, 97.5])
        print(f"  {p[0].upper():<5} {p[1]:>9} - {p[2]:<9}: {point[(p[0], p[1])] - point[(p[0], p[2])]:+.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]")
    print(f"-> {OUT / 'summary_test.csv'}")


if __name__ == "__main__":
    main()
