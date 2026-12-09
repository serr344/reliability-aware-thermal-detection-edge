"""E5: day / night evaluation on val (proposal Sec. 7-8: day/night subsets are evaluated separately).

The reliability models are NOT refitted: the out-of-fold predictions from reliability.py (fitted on all
images) are split by the HIT-UAV filename prefix (0_ = day, 1_ = night) and scored per subset.

Per subset:
  - detection at the operating point (conf 0.25, matching IoU 0.5): precision, recall, missed persons
  - reliability: AUROC and ECE per method, equal average over the 16 conditions, then mean +- std over seeds;
    also clean and the average of the 15 corrupted conditions shown separately
  - paired group bootstrap (2,000 resamples of the subset's original images) 95 % intervals for
    AUROC QARL - B4, AUROC B4 - B1 and ECE QARL - B4 (descriptive)

Input : runs/reliability/oof_<split>.csv, runs/tables/img_<split>_*.csv
Output: runs/reliability/daynight_<split>.csv (per subset, seed, condition, method: AUROC, ECE)
Usage : py src/daynight.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stats import auc, auc_from_idx, ece

OUT = Path("runs/reliability")
TABLES = Path("runs/tables")
N_BOOT, SEED = 2000, 0
METHODS = ["b1", "b2", "b4", "b6", "meta_global", "qarl"]
BOOT_PAIRS = [("auroc", "qarl", "b4"), ("auroc", "b4", "b1"), ("ece", "qarl", "b4")]


def subset_of(names):
    return np.where(pd.Series(names).str.startswith("1_"), "night", "day")


def detection_table(df, split):
    img = pd.concat([pd.read_csv(p) for p in sorted(TABLES.glob(f"img_{split}_*.csv"))])
    img["subset"] = subset_of(img["image"])
    rec = img.groupby(["subset", "condition", "seed"])[["n_persons", "n_correct", "n_missed"]].sum()
    rec["n_images"] = img.groupby(["subset", "condition", "seed"]).size()
    lab = df.groupby(["subset", "condition", "seed"])["label"].agg(["sum", "count"])
    t = rec.join(lab)
    t["precision"] = t["sum"] / t["count"]
    t["recall"] = t["n_correct"] / t["n_persons"]
    return t.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()

    df = pd.read_csv(OUT / f"oof_{a.split}.csv")
    df["subset"] = subset_of(df["image"])
    methods = [m for m in METHODS if m in df.columns]
    seeds = sorted(df["seed"].unique())
    conds = ["clean"] + sorted(c for c in df["condition"].unique() if c != "clean")

    # --- subset sizes and detection at the operating point
    print("E5 day / night (filename prefix 0_ = day, 1_ = night); reliability models not refitted\n")
    det = detection_table(df, a.split)
    for sub in ["day", "night"]:
        d = det[det["subset"] == sub]
        n_img = int(d["n_images"].iloc[0])
        persons = int(d["n_persons"].iloc[0])
        print(f"{sub:>5}: {n_img} images, {persons} persons, "
              f"{int((df['subset'] == sub).sum())} scored detections (all conditions, seeds)")
    print("\ndetection (conf 0.25, IoU 0.5), mean over seeds: clean | mean of 15 corrupted")
    for sub in ["day", "night"]:
        d = det[det["subset"] == sub]
        cl = d[d["condition"] == "clean"]; co = d[d["condition"] != "clean"]
        print(f"  {sub:>5}  precision {cl['precision'].mean():.3f} | {co['precision'].mean():.3f}   "
              f"recall {cl['recall'].mean():.3f} | {co['recall'].mean():.3f}   "
              f"missed/seed {cl['n_missed'].mean():.0f} | {co.groupby('seed')['n_missed'].sum().mean() / 15:.0f}")

    # --- reliability per subset, seed, condition
    rows = []
    for sub in ["day", "night"]:
        for s in seeds:
            for c in conds:
                g = df[(df["subset"] == sub) & (df["seed"] == s) & (df["condition"] == c)]
                y = g["label"].to_numpy().astype(bool)
                for m in methods:
                    p = g[m].to_numpy()
                    rows.append({"subset": sub, "seed": s, "condition": c, "method": m, "n": len(g),
                                 "n_incorrect": int((~y).sum()),
                                 "auroc": auc(p, y, np.ones(len(p))), "ece": ece(p, y.astype(float))})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"daynight_{a.split}.csv", index=False)

    for metric in ["auroc", "ece"]:
        print(f"\n{metric.upper()} per subset, mean over seeds"
              + ("  (lower is better)" if metric == "ece" else ""))
        print(f"  {'':>5} {'':>13}" + "".join(f"{m:>13}" for m in methods))
        for sub in ["day", "night"]:
            x = r[r["subset"] == sub]
            per_seed = x.groupby(["seed", "method"])[metric].mean().unstack()  # equal avg over 16 conditions
            clean = x[x["condition"] == "clean"].groupby("method")[metric].mean()
            corr = x[x["condition"] != "clean"].groupby(["seed", "method"])[metric].mean().unstack().mean()
            print(f"  {sub:>5} {'16-cond avg':>13}" + "".join(
                f"{per_seed[m].mean():>7.3f}±{per_seed[m].std():.3f}" for m in methods))
            print(f"  {'':>5} {'clean':>13}" + "".join(f"{clean[m]:>13.3f}" for m in methods))
            print(f"  {'':>5} {'15 corrupted':>13}" + "".join(f"{corr[m]:>13.3f}" for m in methods))

    # --- paired group bootstrap within each subset
    rng = np.random.default_rng(SEED)
    need = sorted({m for _, x, y_ in BOOT_PAIRS for m in (x, y_)})
    print(f"\npaired group bootstrap ({a.n_boot} resamples of each subset's original images), 95 % CI")
    for sub in ["day", "night"]:
        d = df[df["subset"] == sub].reset_index(drop=True)
        images = np.array(sorted(d["image"].unique()))
        img_idx = np.searchsorted(images, d["image"].to_numpy())
        y = d["label"].to_numpy().astype(bool)
        groups = [(s, np.flatnonzero(((d["seed"] == s) & (d["condition"] == c)).to_numpy()))
                  for s in seeds for c in conds]
        lev = {m: [np.unique(d[m].to_numpy()[ix], return_inverse=True) for _, ix in groups] for m in need}
        pr = {m: d[m].to_numpy() for m in need}

        def summary(w):
            out = {}
            for m in need:
                pa, pe = {s: [] for s in seeds}, {s: [] for s in seeds}
                for (s, ix), (u, inv) in zip(groups, lev[m]):
                    pa[s].append(auc_from_idx(inv, len(u), y[ix], w[ix]))
                    pe[s].append(ece(pr[m][ix], y[ix].astype(float), w=w[ix]))
                out[("auroc", m)] = np.mean([np.nanmean(v) for v in pa.values()])
                out[("ece", m)] = np.mean([np.nanmean(v) for v in pe.values()])
            return out

        point = summary(np.ones(len(d)))
        boot = {p: [] for p in BOOT_PAIRS}
        for i in range(a.n_boot):
            w_img = rng.multinomial(len(images), np.full(len(images), 1 / len(images))).astype(float)
            b = summary(w_img[img_idx])
            for p in BOOT_PAIRS:
                boot[p].append(b[(p[0], p[1])] - b[(p[0], p[2])])
            if (i + 1) % 500 == 0:
                print(f"  {sub} bootstrap {i + 1}/{a.n_boot}", flush=True)
        for p in BOOT_PAIRS:
            lo, hi = np.nanpercentile(boot[p], [2.5, 97.5])
            print(f"  {sub:>5} {p[0].upper():<5} {p[1]:>4} - {p[2]:<4}: "
                  f"{point[(p[0], p[1])] - point[(p[0], p[2])]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    print(f"-> {OUT / f'daynight_{a.split}.csv'}")


if __name__ == "__main__":
    main()
