"""B3 MC Dropout reliability: fitting and comparison with B1 / B4 / QARL (proposal Sec. 4, E2; B3 secondary).

B3 probability = gradient boosting on the MC features of src/b3_mc.py (mc_mean, mc_std, mc_sx1, mc_sy1,
mc_sx2, mc_sy2), with exactly the same procedure as B4 / QARL (reliability.py: grouped outer 5-fold CV with
the same image -> fold map as the main analysis, grouped inner 3-fold tuning, same grid, condition-balanced
weights). b3_raw = the MC mean score itself (uncalibrated, for reference).
  val : out-of-fold predictions                      -> runs/b3/reliability/oof_val.csv
  test: tuned + fitted on all val of the same seed   -> runs/b3/reliability/oof_test.csv (fold = -1)

Comparison. B3 uses its own (dropout) detector, so its detections differ from those of B1 / B4 / QARL and
detection-level pairing is impossible. Each method is scored on its own detections (AUROC and ECE per seed
and condition, equal average over the 16 conditions, mean over the B3 seeds). The original image is still
the common unit: the bootstrap (2,000 resamples of original images) gives every method the same image
weights, so differences such as QARL - B3 get a paired group bootstrap interval over images
(descriptive; not the primary test). Main methods use only the seeds that B3 has.

Usage:
  py src/b3_reliability.py                 # val OOF (+ test if the test tables exist), then the comparison
  py src/b3_reliability.py --overwrite     # refit
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from reliability import FOLD_SEED, N_OUTER, balanced_weights, fit_oof, folds_by_image, make_model, tune
from stats import auc, ece

TABLES = Path("runs/b3/tables")
OUT = Path("runs/b3/reliability")
MAIN = Path("runs/reliability")
FEATS = ["mc_mean", "mc_std", "mc_sx1", "mc_sy1", "mc_sx2", "mc_sy2"]
KEYS = ["image", "condition", "seed", "det_id", "label"]
N_BOOT, SEED = 2000, 0
MAIN_METHODS = ["b1", "b4", "qarl"]
PAIRS = [("qarl", "b3"), ("b4", "b3"), ("b3", "b1"), ("b3", "b3_raw")]


def load(split):
    files = sorted(glob.glob(str(TABLES / f"det_{split}_*_s*.csv")))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df["label"] != -1].reset_index(drop=True)


def fit(val, test):
    main_val = pd.read_csv(MAIN / "oof_val.csv", usecols=["image", "fold"]).drop_duplicates("image")
    fold_of = dict(zip(main_val["image"], main_val["fold"]))          # same image -> fold map as the main run
    extra = sorted(set(val["image"]) - set(fold_of))
    fold_of.update(folds_by_image(extra, N_OUTER, FOLD_SEED) if extra else {})
    oof, pred = [], []
    for seed, v in val.groupby("seed"):
        v = v.reset_index(drop=True)
        r = v[KEYS].copy()
        r["fold"] = v["image"].map(fold_of).astype(int)
        r["b3_raw"] = v["mc_mean"]
        print(f"b3 | seed {seed}: {len(v)} val detections (OOF)", flush=True)
        r["b3"] = fit_oof(v, FEATS, r["fold"].to_numpy())
        oof.append(r)
        if test is not None and (test["seed"] == seed).any():
            te = test[test["seed"] == seed].reset_index(drop=True)
            X, y, g, c = v[FEATS].to_numpy(float), v["label"].to_numpy(int), v["image"].to_numpy(), v["condition"].to_numpy()
            p = tune(X, y, g, c)
            m = make_model(p).fit(X, y, sample_weight=balanced_weights(c))
            q = te[KEYS].copy()
            q["fold"] = -1
            q["b3_raw"] = te["mc_mean"]
            q["b3"] = m.predict_proba(te[FEATS].to_numpy(float))[:, 1]
            pred.append(q)
            print(f"b3 | seed {seed}: final model {p} -> {len(te)} test detections", flush=True)
    return pd.concat(oof, ignore_index=True), (pd.concat(pred, ignore_index=True) if pred else None)


def compare(split, b3, n_boot):
    seeds = [int(s) for s in sorted(b3["seed"].unique())]
    main = pd.read_csv(MAIN / f"oof_{split}.csv")
    main = main[main["seed"].isin(seeds)].reset_index(drop=True)
    conds = sorted(main["condition"].unique())
    sets = {m: main for m in MAIN_METHODS} | {"b3_raw": b3, "b3": b3}
    images = np.array(sorted(set(main["image"]) | set(b3["image"])))

    pre = {}
    for m, d in sets.items():
        img = np.searchsorted(images, d["image"].to_numpy())
        y = d["label"].to_numpy()
        pre[m] = [(s, c, ix, y[ix].astype(bool), y[ix].astype(float), d[m].to_numpy()[ix], img[ix])
                  for s in seeds for c in conds
                  for ix in [np.flatnonzero(((d["seed"] == s) & (d["condition"] == c)).to_numpy())]]

    def summary(w_img):
        res = {}
        for m, groups in pre.items():
            au, ec = {s: [] for s in seeds}, {s: [] for s in seeds}
            for s, c, ix, yb, yf, p, img in groups:
                if len(ix) == 0:
                    continue
                w = w_img[img]
                au[s].append(auc(p, yb, w)); ec[s].append(ece(p, yf, w=w))
            res[m] = (np.mean([np.nanmean(v) for v in au.values()]), np.mean([np.nanmean(v) for v in ec.values()]))
        return res

    point = summary(np.ones(len(images)))
    rows = [{"split": split, "method": m, "auroc": point[m][0], "ece": point[m][1]} for m in sets]
    print(f"\n{split}: each method on its own detections, equal average over 16 conditions, mean over seeds {seeds}")
    for m in sets:
        print(f"  {m:<7} AUROC {point[m][0]:.4f}   ECE {point[m][1]:.4f}")

    rng = np.random.default_rng(SEED)
    boot = {p: ([], []) for p in PAIRS}
    for i in range(n_boot):
        w = rng.multinomial(len(images), np.full(len(images), 1 / len(images))).astype(float)
        r = summary(w)
        for p in PAIRS:
            boot[p][0].append(r[p[0]][0] - r[p[1]][0]); boot[p][1].append(r[p[0]][1] - r[p[1]][1])
        if (i + 1) % 500 == 0:
            print(f"  bootstrap {i + 1}/{n_boot}", flush=True)
    print(f"\ngroup bootstrap over {len(images)} original images ({n_boot} resamples), 95 % percentile CI "
          f"(different detections per method; descriptive)")
    for p in PAIRS:
        row = {"split": split, "method": f"{p[0]}-{p[1]}"}
        for k, name in enumerate(["auroc", "ece"]):
            lo, hi = np.percentile(boot[p][k], [2.5, 97.5])
            d = point[p[0]][k] - point[p[1]][k]
            row |= {name: d, f"{name}_lo": lo, f"{name}_hi": hi}
            print(f"  {name.upper():<5} {p[0]:>6} - {p[1]:<6}: {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
        rows.append(row)

    per = []
    for m, groups in pre.items():
        for s, c, ix, yb, yf, p, img in groups:
            if len(ix):
                per.append({"seed": s, "condition": c, "method": m, "n": len(ix),
                            "auroc": auc(p, yb, np.ones(len(ix))), "ece": ece(p, yf)})
    per = pd.DataFrame(per)
    print("\nper condition, mean over seeds")
    print(per.pivot_table(index="condition", columns="method", values="auroc")[list(sets)].round(3).add_prefix("AUROC ").to_string())
    print(per.pivot_table(index="condition", columns="method", values="ece")[list(sets)].round(3).add_prefix("ECE ").to_string())
    return pd.DataFrame(rows), per


def detection_summary(split, seeds):
    b3 = pd.concat([pd.read_csv(f) for f in glob.glob(str(TABLES / f"summary_{split}_s*.csv"))])
    main = pd.read_csv(Path("runs/tables") / f"summary_{split}.csv")
    print(f"\n{split}: detection at conf 0.25 / IoU 0.5 (B3 = MC mean of the dropout detector), mean over seeds {seeds}")
    for name, d in [("main", main[main["seed"].isin(seeds)]), ("B3", b3[b3["seed"].isin(seeds)])]:
        cl = d[d["condition"] == "clean"]; co = d[d["condition"] != "clean"]
        print(f"  {name:<5} clean P {cl['precision'].mean():.3f} R {cl['recall'].mean():.3f} | "
              f"15 corrupted P {co['precision'].mean():.3f} R {co['recall'].mean():.3f} | "
              f"detections {int(d['detections'].sum())}")
    if "mc_forward_ms" in b3 and pd.to_numeric(b3["mc_forward_ms"], errors="coerce").notna().any():
        print(f"  B3 MC forward ({split}, this machine): median {pd.to_numeric(b3['mc_forward_ms'], errors='coerce').median():.0f} ms/img")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {s: OUT / f"oof_{s}.csv" for s in ["val", "test"]}
    val, test = load("val"), load("test")
    assert val is not None, "no B3 val tables: run src/b3_mc.py --split val first"
    if test is not None:
        assert set(test["seed"]) <= set(val["seed"]), "test seeds without val tables"
    if a.overwrite or not paths["val"].exists() or (test is not None and not paths["test"].exists()):
        oof, pred = fit(val, test)
        oof.to_csv(paths["val"], index=False)
        if pred is not None:
            pred.to_csv(paths["test"], index=False)
    for split, path in paths.items():
        if not path.exists():
            continue
        b3 = pd.read_csv(path)
        detection_summary(split, [int(s) for s in sorted(b3["seed"].unique())])
        res, per = compare(split, b3, a.n_boot)
        res.to_csv(OUT / f"compare_{split}.csv", index=False)
        per.to_csv(OUT / f"per_condition_{split}.csv", index=False)
        print(f"-> {OUT / f'compare_{split}.csv'}\n-> {OUT / f'per_condition_{split}.csv'}")


if __name__ == "__main__":
    main()
