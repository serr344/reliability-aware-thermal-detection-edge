"""Risk-coverage curves and AURC (proposal Sec. 8.3).

Detections are accepted in order of decreasing reliability p. At coverage c (share of detections accepted)
the risk is the share of incorrect detections among the accepted ones. A good reliability score keeps the risk
low at high coverage. Tied predictions are accepted together (the curve is evaluated at the end of each tie
group), so methods with many ties (B6, image-level scores) are not favoured by an arbitrary order.
AURC = area under the risk-coverage curve (lower is better), per seed and condition, equal average over the
16 conditions, then mean over seeds (as AUROC / ECE). Also reported: risk at 50 % and 80 % coverage.
B2 has the same ranking as B1 and therefore the same curve; it is left out.

Figure: mean curve over seeds; left all 16 conditions (each condition weighted equally), right clean only.
B3 (own dropout detectors, runs/b3/reliability/oof_<split>.csv) is added when available; its detections differ.

Input : runs/reliability/oof_<split>.csv
Output: runs/reliability/aurc_<split>.csv, runs/reliability/risk_coverage_<split>.png
Usage : py src/risk_coverage.py --split test
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("runs/reliability")
B3 = Path("runs/b3/reliability")
METHODS = ["b1", "b6", "b4", "meta_global", "qarl"]
NAMES = {"b1": "B1 raw score", "b6": "B6 quality only", "b4": "B4 MetaDetect", "meta_global": "MetaDetect + global",
         "qarl": "QARL", "b3": "B3 MC Dropout"}
GRID = np.linspace(0.01, 1.0, 100)


def curve(p, y, w):
    """Coverage and risk at the end of every tie group (descending p), weighted."""
    order = np.argsort(-p, kind="stable")
    p, y, w = p[order], y[order], w[order]
    cw, ce = np.cumsum(w), np.cumsum(w * (1 - y))
    ends = np.r_[np.flatnonzero(np.diff(p) != 0), len(p) - 1]
    return cw[ends] / cw[-1], ce[ends] / cw[ends]


def on_grid(cov, risk):
    """Risk at the GRID coverages (step function: smallest accepted set with coverage >= c)."""
    idx = np.minimum(np.searchsorted(cov, GRID - 1e-12), len(cov) - 1)
    return risk[idx]


def aurc(cov, risk):
    return float(np.sum(np.diff(np.r_[0.0, cov]) * risk))


def balanced(cond):
    vals, inv, counts = np.unique(cond, return_inverse=True, return_counts=True)
    return (len(cond) / (len(vals) * counts))[inv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    sets = []
    df = pd.read_csv(OUT / f"oof_{a.split}.csv")
    sets += [(m, df) for m in METHODS if m in df.columns]
    b3p = B3 / f"oof_{a.split}.csv"
    if b3p.exists():
        sets.append(("b3", pd.read_csv(b3p)))

    rows, curves = [], {m: {"all": [], "clean": []} for m, _ in sets}
    for m, d in sets:
        for s in sorted(d["seed"].unique()):
            ds = d[d["seed"] == s]
            for c, g in ds.groupby("condition"):
                p, y = g[m].to_numpy(), g["label"].to_numpy(float)
                cov, risk = curve(p, y, np.ones(len(g)))
                r = on_grid(cov, risk)
                rows.append({"method": m, "seed": s, "condition": c, "n": len(g), "aurc": aurc(cov, risk),
                             "risk_at_50": r[49], "risk_at_80": r[79], "risk_at_100": risk[-1]})
                if c == "clean":
                    curves[m]["clean"].append(r)
            p, y = ds[m].to_numpy(), ds["label"].to_numpy(float)
            curves[m]["all"].append(on_grid(*curve(p, y, balanced(ds["condition"].to_numpy()))))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"aurc_{a.split}.csv", index=False)

    order = [m for m, _ in sets]
    per_seed = r.groupby(["method", "seed"])[["aurc", "risk_at_50", "risk_at_80", "risk_at_100"]].mean()
    summ = per_seed.groupby("method").agg(["mean", "std"]).loc[order]
    print(f"{a.split}: risk-coverage, equal average over 16 conditions, mean (sd) over seeds; lower is better")
    print(f"{'method':<22}{'AURC':>16}{'risk@50%':>16}{'risk@80%':>16}{'risk@100%':>12}")
    for m in order:
        f = lambda k: f"{summ.loc[m, (k, 'mean')]:.4f} ({summ.loc[m, (k, 'std')]:.4f})"
        print(f"{NAMES[m]:<22}{f('aurc'):>16}{f('risk_at_50'):>16}{f('risk_at_80'):>16}"
              f"{summ.loc[m, ('risk_at_100', 'mean')]:>12.4f}")
    if "b3" in order:
        print("note: B3 is evaluated on its own detections (different detector), so risk@100% differs")
    print("\nAURC per condition, mean over seeds")
    print(r.pivot_table(index="condition", columns="method", values="aurc")[order].round(4).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, key, title in [(axes[0], "all", "All 16 conditions (equal weight)"), (axes[1], "clean", "Clean")]:
        for m in order:
            ax.plot(GRID, np.mean(curves[m][key], axis=0), label=NAMES[m],
                    ls="--" if m in ("b3", "b6") else "-", lw=2 if m == "qarl" else 1.3)
        ax.set_xlabel("Coverage (share of detections accepted)")
        ax.set_ylabel("Risk (share incorrect among accepted)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Risk-coverage, {a.split} split, mean over seeds")
    fig.tight_layout()
    fig.savefig(OUT / f"risk_coverage_{a.split}.png", dpi=200)
    print(f"\n-> {OUT / f'aurc_{a.split}.csv'}\n-> {OUT / f'risk_coverage_{a.split}.png'}")


if __name__ == "__main__":
    main()
