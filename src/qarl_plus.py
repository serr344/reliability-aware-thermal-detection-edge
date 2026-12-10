"""QARL+ (EXPLORATORY, not in the proposal; defined 2026-12-10 before any run).

Three models, fitted exactly like the main models (src/reliability.py: per detector seed, same outer
5-fold map grouped by original image, inner grouped 3-fold tuning on the same grid, condition-balanced
weights); only the features differ:
  qarl_g1   : QARL + G1 localisation agreement (a_iou, a_offset, a_inside, a_fill)
  qarl_g2   : QARL + G2 box-level quality      (q_blur, q_blur_rel, q_noise, q_edge)
  qarl_plus : QARL + G1 + G2   <- the QARL+ model; g1 / g2 only explain where a change comes from

Pre-specified comparisons (val, out-of-fold; descriptive, the main analysis is unchanged):
  primary   : AUROC qarl_plus - qarl (equal average over 16 conditions, mean over seeds),
              paired group bootstrap 95 % CI (2,000 resamples of original images)
  secondary : ECE qarl_plus - qarl; AUROC qarl_g1 - qarl, qarl_g2 - qarl, qarl_plus - b4;
              three-level labels (thresholds as in src/thresholds.py): share of POORLY LOCALISED
              incorrect detections (IoU 0.1-0.5 with a person) labelled unreliable, and reliable
              precision at severe motion blur

Input : runs/features/meta_, quality_, qarl_plus_<split>.csv; runs/reliability/oof_<split>.csv (b1, b4, qarl)
Output: runs/reliability/qarl_plus/oof_<method>_<split>.csv (cached), summary_<split>.csv
Usage : py src/qarl_plus.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reliability import FEATURES, FOLD_SEED, GLOBAL, KEYS, LOCAL, N_OUTER, balanced_weights, fit_oof, folds_by_image
from stats import auc_from_idx, ece
from thresholds import choose

MAIN = Path("runs/reliability")
OUT = MAIN / "qarl_plus"
GT_JSON = Path("data/raw/hit-uav/normal_json/annotations/{split}.json")
G1 = ["a_iou", "a_offset", "a_inside", "a_fill"]
G2 = ["q_blur", "q_blur_rel", "q_noise", "q_edge"]
NEW = ["qarl_g1", "qarl_g2", "qarl_plus"]
REF = ["b1", "b4", "qarl"]
PAIRS = [("auroc", "qarl_plus", "qarl"), ("auroc", "qarl_g1", "qarl"), ("auroc", "qarl_g2", "qarl"),
         ("auroc", "qarl_plus", "b4"), ("ece", "qarl_plus", "qarl"), ("ece", "qarl_plus", "b4")]
N_BOOT, SEED = 2000, 0


def error_type(df, split):
    """background (IoU < 0.1 with every person), poor_loc (0.1-0.5), duplicate (>= 0.5); correct -> ''."""
    with open(str(GT_JSON).format(split=split), encoding="utf-8") as f:
        d = json.load(f)
    fname = {i["id"]: i["filename"] for i in d["images"]}
    gt = {}
    for a in d["annotation"]:
        if a["category_id"] == 0:
            x, y, w, h = a["bbox"]
            gt.setdefault(fname[a["image_id"]], []).append([x, y, x + w, y + h])
    best = np.zeros(len(df))
    for img, ix in df.groupby("image").indices.items():
        if img not in gt:
            continue
        g = np.array(gt[img]); b = df[["k_x1", "k_y1", "k_x2", "k_y2"]].to_numpy()[ix]
        iw = np.clip(np.minimum(b[:, None, 2], g[None, :, 2]) - np.maximum(b[:, None, 0], g[None, :, 0]), 0, None)
        ih = np.clip(np.minimum(b[:, None, 3], g[None, :, 3]) - np.maximum(b[:, None, 1], g[None, :, 1]), 0, None)
        inter = iw * ih
        union = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[:, None] + ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))[None] - inter
        best[ix] = (inter / union).max(1)
    t = np.where(best < 0.1, "background", np.where(best < 0.5, "poor_loc", "duplicate"))
    return np.where(df["label"].to_numpy() == 1, "", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--methods", nargs="+", default=NEW, choices=NEW)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()

    # ---------------- fitting (cached)
    meta = pd.read_csv(FEATURES / f"meta_{a.split}.csv")
    meta_feats = [c for c in meta.columns if c not in KEYS]
    for name in ["quality", "qarl_plus"]:
        meta = meta.merge(pd.read_csv(FEATURES / f"{name}_{a.split}.csv"), on=KEYS, how="left", validate="one_to_one")
    assert meta[GLOBAL + LOCAL + G1 + G2].notna().all().all(), "features missing for some detections"
    qarl = meta_feats + GLOBAL + LOCAL
    feature_sets = {"qarl_g1": qarl + G1, "qarl_g2": qarl + G2, "qarl_plus": qarl + G1 + G2}
    fold_of = folds_by_image(meta["image"], N_OUTER, FOLD_SEED)       # same map as the main models
    OUT.mkdir(parents=True, exist_ok=True)
    for m in NEW:
        path = OUT / f"oof_{m}_{a.split}.csv"
        if m in a.methods and (a.overwrite or not path.exists()):
            parts = []
            for seed, df in meta.groupby("seed"):
                df = df.reset_index(drop=True)
                print(f"{m} | seed {seed}: {len(df)} detections, {len(feature_sets[m])} features", flush=True)
                res = df[KEYS].copy()
                res["fold"] = df["image"].map(fold_of)
                res["p"] = fit_oof(df, feature_sets[m], res["fold"].to_numpy())
                parts.append(res)
            pd.concat(parts, ignore_index=True).to_csv(path, index=False)

    # ---------------- evaluation
    df = pd.read_csv(MAIN / f"oof_{a.split}.csv")[KEYS + ["fold"] + REF]
    methods = REF + [m for m in NEW if (OUT / f"oof_{m}_{a.split}.csv").exists()]
    for m in methods[len(REF):]:
        p = pd.read_csv(OUT / f"oof_{m}_{a.split}.csv")[KEYS + ["p"]].rename(columns={"p": m})
        df = df.merge(p, on=KEYS, how="left", validate="one_to_one")
    df = df.merge(meta[KEYS + ["k_x1", "k_y1", "k_x2", "k_y2"]], on=KEYS, how="left", validate="one_to_one")
    df["err"] = error_type(df, a.split)
    y = df["label"].to_numpy().astype(bool)
    seeds = sorted(df["seed"].unique())
    conds = ["clean"] + sorted(c for c in df["condition"].unique() if c != "clean")
    groups = [(s, c, np.flatnonzero(((df["seed"] == s) & (df["condition"] == c)).to_numpy()))
              for s in seeds for c in conds]
    P = {m: df[m].to_numpy() for m in methods}

    # three-level labels, thresholds per seed and outer fold from the other folds (as thresholds.py)
    cond, fold = df["condition"].to_numpy(), df["fold"].to_numpy()
    L = {}
    for m in methods:
        out = np.empty(len(df), dtype=object)
        for s in seeds:
            for k in np.unique(fold):
                sd = (df["seed"] == s).to_numpy()
                tr, te = sd & (fold != k), sd & (fold == k)
                th, tl = choose(P[m][tr], y[tr].astype(float), balanced_weights(cond[tr]))
                out[te] = np.where(P[m][te] >= th, "reliable", np.where(P[m][te] < tl, "unreliable", "uncertain"))
        L[m] = out

    rows = []
    for s, c, ix in groups:
        for m in methods:
            u, inv = np.unique(P[m][ix], return_inverse=True)
            lab, yy, et = L[m][ix], y[ix], df["err"].to_numpy()[ix]
            rel, unr = lab == "reliable", lab == "unreliable"
            pl = et == "poor_loc"
            rows.append({"seed": s, "condition": c, "method": m,
                         "auroc": auc_from_idx(inv, len(u), yy, np.ones(len(ix))),
                         "ece": ece(P[m][ix], yy.astype(float)),
                         "rel_precision": yy[rel].mean() if rel.any() else np.nan,
                         "rel_coverage": rel.mean(),
                         "incorrect_captured": unr[~yy].mean() if (~yy).any() else np.nan,
                         "poor_loc_captured": unr[pl].mean() if pl.any() else np.nan})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"summary_{a.split}.csv", index=False)

    metr = ["auroc", "ece", "rel_precision", "rel_coverage", "incorrect_captured", "poor_loc_captured"]
    ps = r.groupby(["seed", "method"])[metr].mean()
    summ = ps.groupby("method").agg(["mean", "std"]).loc[methods]
    print("\nQARL+ (exploratory), equal average over 16 conditions, mean (sd) over seeds")
    print(f"{'method':<11}" + "".join(f"{c:>22}" for c in metr))
    for m in methods:
        print(f"{m:<11}" + "".join(f"{summ.loc[m, (c, 'mean')]:>15.3f} ({summ.loc[m, (c, 'std')]:.3f})" for c in metr))
    print("\nAUROC per condition, mean over seeds")
    print(r.pivot_table(index="condition", columns="method", values="auroc")[methods].loc[conds].round(3).to_string())
    mb = r[r["condition"] == "motion_blur/severe"].groupby("method")[["rel_precision", "poor_loc_captured"]].mean()
    print("\nsevere motion blur: reliable precision | poor-localisation errors captured")
    print("  " + ", ".join(f"{m} {mb.loc[m, 'rel_precision']:.3f} | {mb.loc[m, 'poor_loc_captured']:.3f}" for m in methods))
    et = df.loc[~y, "err"].value_counts(normalize=True)
    print("incorrect detections by type (all conditions, seeds): " + ", ".join(f"{k} {v:.2f}" for k, v in et.items()))

    # ---------------- paired group bootstrap
    pairs = [p for p in PAIRS if p[1] in methods and p[2] in methods]
    need = sorted({m for _, x, z in pairs for m in (x, z)})
    lev = {m: [np.unique(P[m][ix], return_inverse=True) for _, _, ix in groups] for m in need}
    images = np.array(sorted(df["image"].unique()))
    img_idx = np.searchsorted(images, df["image"].to_numpy())

    def summary(w):
        o = {}
        for m in need:
            pa, pe = {s: [] for s in seeds}, {s: [] for s in seeds}
            for (s, _, ix), (u, inv) in zip(groups, lev[m]):
                pa[s].append(auc_from_idx(inv, len(u), y[ix], w[ix]))
                pe[s].append(ece(P[m][ix], y[ix].astype(float), w=w[ix]))
            o[("auroc", m)] = np.mean([np.nanmean(v) for v in pa.values()])
            o[("ece", m)] = np.mean([np.nanmean(v) for v in pe.values()])
        return o

    point = summary(np.ones(len(df)))
    rng = np.random.default_rng(SEED)
    boot = {p: [] for p in pairs}
    for i in range(a.n_boot):
        wi = rng.multinomial(len(images), np.full(len(images), 1 / len(images))).astype(float)
        b = summary(wi[img_idx])
        for p in pairs:
            boot[p].append(b[(p[0], p[1])] - b[(p[0], p[2])])
        if (i + 1) % 500 == 0:
            print(f"  bootstrap {i + 1}/{a.n_boot}", flush=True)
    print(f"\npaired group bootstrap ({a.n_boot} resamples of {len(images)} original images), 95 % CI "
          "(ECE: negative = better)")
    for p in pairs:
        lo, hi = np.percentile(boot[p], [2.5, 97.5])
        tag = "  <- primary" if p == PAIRS[0] else ""
        print(f"  {p[0].upper():<5} {p[1]:>9} - {p[2]:<4}: {point[(p[0], p[1])] - point[(p[0], p[2])]:+.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]{tag}")
    print(f"-> {OUT / f'summary_{a.split}.csv'}")


if __name__ == "__main__":
    main()
