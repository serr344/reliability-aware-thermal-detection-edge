"""Figures for the report (Round 2) and a simplified demo panel. Reads existing results only, trains nothing.

Figures (runs/figures/):
  fig1_corruption_grid.png   one test image: clean + 5 corruptions x 3 severities
  fig2_e1_map.png            E1: detector mAP50-95 on test per corruption and severity (mean +- sd over 3 seeds)
  fig3_condition_auroc_ece.png  AUROC and ECE per test condition, mean over 3 seeds (B1, B2, B4, QARL)
  fig4_reliability_diagram.png  reliability diagram on test, all seeds, each condition weighted equally
  fig5_pi_timing.png         E6: median time per pipeline stage on the Raspberry Pi 5, FP32 vs INT8 (seed 42)
  demo_*.png                 demo panels (seed 42, test, labels at the 90 % target):
                             plain YOLO | B4 labels | QARL labels

Demo images are chosen by a rule, not by eye (the severe Gaussian noise case in (b) was added after the
first panels had been seen):
  (a) 3 random clean test images with >= 3 persons (numpy rng seed 0)
  (b) severe low contrast and severe Gaussian noise: the image with the most B4 / QARL label disagreements
  (c) failure cases: the QARL "reliable" detection with the highest p that is incorrect (any condition),
      and the clean image with the most missed persons
The selected images are written to runs/figures/demo_selection.csv.

Inputs: runs/reliability/{oof_test,labels_test,ece_test}.csv, runs/eval/e1_test_summary.csv,
        runs/edge/bench/bench_{fp32,int8}_s42.json, runs/tables/det_test_*_s42.csv, test images, test.json
Usage : py src/figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image

from match import CONDITIONS, image_path, load_gt
from stats import ECE_BINS

OUT = Path("runs/figures")
REL = Path("runs/reliability")
TABLES = Path("runs/tables")
SEED = 42
CORR = ["gaussian_noise", "motion_blur", "low_contrast", "low_resolution", "impulse_noise"]
LEVELS = ["mild", "moderate", "severe"]
CNAME = {"gaussian_noise": "Gaussian noise", "motion_blur": "Motion blur", "low_contrast": "Low contrast",
         "low_resolution": "Low resolution", "impulse_noise": "Impulse noise"}
METHOD = {"b1": "B1 raw score", "b2": "B2 temperature", "b4": "B4 MetaDetect", "qarl": "QARL"}
MCOL = {"b1": "#257de0", "b2": "#f47230", "b4": "#00b894", "qarl": "#6a4ce2"}
MMARK = {"b1": "o", "b2": "s", "b4": "^", "qarl": "D"}
CCOL = dict(zip(CORR, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
LCOL = {"reliable": "#1a9e3a", "uncertain": "#f2c200", "unreliable": "#e8343a"}
TEXT2 = "#666666"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})


def short(cond):
    if cond == "clean":
        return "clean"
    c, l = cond.split("/")
    return f"{CNAME[c].split()[0][:5]}. {l[:3]}" if c != "low_resolution" else f"LowRes {l[:3]}"


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- fig 1
def fig_corruption_grid(fname):
    fig, axes = plt.subplots(len(LEVELS), len(CORR) + 1, figsize=(13, 5.6))
    clean = Image.open(image_path("test", "clean", fname)).convert("L")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    for r, lev in enumerate(LEVELS):
        if r == 1:
            axes[r, 0].imshow(clean, cmap="gray", vmin=0, vmax=255)
            axes[r, 0].set_title("Clean", fontsize=10)
        else:
            axes[r, 0].axis("off")
        for c, corr in enumerate(CORR):
            a = axes[r, c + 1]
            a.imshow(Image.open(image_path("test", f"{corr}/{lev}", fname)).convert("L"), cmap="gray", vmin=0, vmax=255)
            if r == 0:
                a.set_title(CNAME[corr], fontsize=10)
        axes[r, 1].set_ylabel(lev, fontsize=10)
    fig.suptitle(f"Synthetic test degradations, one test image ({fname})", fontsize=10)
    fig.subplots_adjust(wspace=0.12, hspace=0.06)
    save(fig, "fig1_corruption_grid.png")


# ---------------------------------------------------------------- fig 2
def fig_e1():
    e = pd.read_csv("runs/eval/e1_test_summary.csv")
    clean = e[e["corruption"] == "clean"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col in zip(axes, ["mAP50", "mAP50-95"]):
        x = np.arange(4)
        for corr in CORR:
            g = e[e["corruption"] == corr].set_index("level").loc[LEVELS]
            m = np.r_[clean[f"{col}_mean"], g[f"{col}_mean"].to_numpy()]
            sd = np.r_[clean[f"{col}_sd"], g[f"{col}_sd"].to_numpy()]
            ax.errorbar(x, m, yerr=sd, color=CCOL[corr], marker="o", ms=5, lw=2, capsize=3, label=CNAME[corr])
        ax.set_xticks(x, ["clean", "mild", "moderate", "severe"])
        ax.set_ylim(0, 1 if col == "mAP50" else 0.6)
        ax.set_ylabel(f"{col} (test)")
        ax.set_title(f"Detector {col} on test, mean ± sd over 3 seeds", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "fig2_e1_map.png")


# ---------------------------------------------------------------- fig 3
def auroc(p, y):
    from stats import auc
    return auc(p, y == 1, np.ones(len(p)))


def fig_condition(oof):
    rows = []
    for (s, c), g in oof.groupby(["seed", "condition"]):
        y = g["label"].to_numpy()
        for m in ["b1", "b4", "qarl"]:
            rows.append({"seed": s, "condition": c, "method": m, "auroc": auroc(g[m].to_numpy(), y)})
    a = pd.DataFrame(rows).groupby(["condition", "method"])["auroc"].mean().unstack()
    e = pd.read_csv(REL / "ece_test.csv").groupby(["condition", "method"])["ece"].mean().unstack()
    conds = CONDITIONS
    x = np.arange(len(conds))
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for m in ["b1", "b4", "qarl"]:
        axes[0].plot(x, a.loc[conds, m], color=MCOL[m], marker=MMARK[m], ms=6, lw=0, label=METHOD[m])
    axes[0].set_ylabel("AUROC (higher is better)")
    axes[0].set_title("Per test condition, mean over 3 seeds (B2 has the same ranking as B1, so the same AUROC)",
                      fontsize=9)
    for m in ["b1", "b2", "b4", "qarl"]:
        axes[1].plot(x, e.loc[conds, m], color=MCOL[m], marker=MMARK[m], ms=6, lw=0, label=METHOD[m])
    axes[1].set_ylabel(f"ECE, {ECE_BINS} bins (lower is better)")
    for ax in axes:
        for b in [0.5, 3.5, 6.5, 9.5, 12.5]:
            ax.axvline(b, color="#cccccc", lw=0.8)
    axes[1].set_xticks(x, [short(c) for c in conds], rotation=45, ha="right")
    axes[0].legend(frameon=False, ncol=3, fontsize=8, loc="lower left")
    axes[1].legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    save(fig, "fig3_condition_auroc_ece.png")
    a.loc[conds].add_suffix("_auroc").join(e.loc[conds].add_suffix("_ece")).to_csv(OUT / "fig3_values.csv")


# ---------------------------------------------------------------- fig 4
def fig_reliability(oof):
    w = oof.groupby(["seed", "condition"])["label"].transform(lambda s: 1.0 / len(s)).to_numpy()
    y = oof["label"].to_numpy(float)
    reported = pd.read_csv(REL / "ece_test.csv").groupby("method")["ece"].mean()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    edges = np.linspace(0, 1, ECE_BINS + 1)
    for ax, m in zip(axes, ["b1", "b2", "b4", "qarl"]):
        p = oof[m].to_numpy()
        b = np.minimum((p * ECE_BINS).astype(int), ECE_BINS - 1)
        wt = np.bincount(b, w, ECE_BINS)
        acc = np.bincount(b, w * y, ECE_BINS) / np.maximum(wt, 1e-12)
        conf = np.bincount(b, w * p, ECE_BINS) / np.maximum(wt, 1e-12)
        ok = wt > 0
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
        ax.bar(edges[:-1][ok], acc[ok], width=1 / ECE_BINS * 0.9, align="edge", color=MCOL[m], alpha=0.85)
        ax.plot(conf[ok], acc[ok], color="#191919", marker="o", ms=3, lw=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{METHOD[m]}\nECE {reported[m]:.3f}", fontsize=9)
        ax.set_xlabel("predicted reliability p")
    axes[0].set_ylabel("observed share correct")
    fig.suptitle("Reliability diagram on test (3 seeds pooled, each condition weighted equally; "
                 "ECE = reported mean over seeds and conditions)", fontsize=9, y=1.04)
    save(fig, "fig4_reliability_diagram.png")


# ---------------------------------------------------------------- fig 5
def fig_pi():
    stages = [("read", "read"), ("pre", "preprocess"), ("infer", "detector inference"), ("post", "decode"),
              ("nms", "NMS"), ("meta", "MetaDetect features"), ("quality", "quality features"),
              ("clf_qarl", "QARL classifier")]
    cols = ["#bbbbbb", "#999999", "#257de0", "#777777", "#555555", "#00b894", "#f47230", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    for i, prec in enumerate(["fp32", "int8"]):
        b = json.load(open(f"runs/edge/bench/bench_{prec}_s{SEED}.json"))
        left = 0.0
        for (k, name), col in zip(stages, cols):
            v = b["stages_ms"][k]["median"]
            ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=1.5, height=0.6,
                    label=name if i == 0 else None)
            left += v
        pipe = b["pipelines_ms"]
        ax.text(left + 3, i, f"end-to-end mean: QARL {pipe['qarl']['mean']:.1f} ms "
                             f"({1000 / pipe['qarl']['mean']:.2f} FPS), detector only "
                             f"{pipe['detector']['mean']:.1f} ms", va="center", fontsize=8, color="#191919")
    ax.set_yticks([0, 1], ["FP32", "INT8"])
    ax.invert_yaxis()
    ax.set_xlim(0, 420)
    ax.set_xlabel("median time per image on Raspberry Pi 5 (ms), stages stacked, seed 42")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.38))
    save(fig, "fig5_pi_timing.png")


# ---------------------------------------------------------------- demo
def load_det(conds):
    parts = []
    for c in conds:
        t = pd.read_csv(TABLES / f"det_test_{c.replace('/', '_')}_s{SEED}.csv")
        t["condition"] = c
        parts.append(t)
    d = pd.concat(parts, ignore_index=True)
    lab = pd.read_csv(REL / "labels_test.csv")
    lab = lab[lab["seed"] == SEED].rename(columns={"b4": "lab_b4", "qarl": "lab_qarl"})
    d = d.merge(lab[["image", "condition", "det_id", "lab_b4", "lab_qarl"]], on=["image", "condition", "det_id"],
                how="left")
    return d


def missed_gt(dets, persons):
    """GT persons not matched by any correct detection (label 1, IoU >= 0.5, greedy by score as in match.py)."""
    used = np.zeros(len(persons), bool)
    for _, r in dets.sort_values("score", ascending=False).iterrows():
        if r["label"] != 1:
            continue
        b = np.array([r.x1, r.y1, r.x2, r.y2])
        ix = np.clip(np.minimum(b[2], persons[:, 2]) - np.maximum(b[0], persons[:, 0]), 0, None)
        iy = np.clip(np.minimum(b[3], persons[:, 3]) - np.maximum(b[1], persons[:, 1]), 0, None)
        inter = ix * iy
        union = (b[2] - b[0]) * (b[3] - b[1]) + (persons[:, 2] - persons[:, 0]) * (persons[:, 3] - persons[:, 1]) - inter
        iou = np.where(used, -1, inter / np.maximum(union, 1e-9))
        if len(iou) and iou.max() >= 0.5:
            used[int(iou.argmax())] = True
    return persons[~used]


def crop_box(boxes, w, h, focus=None, cw=320):
    """Zoom window (cw wide, image aspect, 2x zoom) that holds the most boxes; centred on `focus` if given."""
    ch = cw * h / w
    if len(boxes) == 0:
        return 0, 0, w, h
    centers = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
    if focus is not None:
        cx, cy = (focus[0] + focus[2]) / 2, (focus[1] + focus[3]) / 2
    else:
        inside = [((np.abs(centers[:, 0] - c[0]) < cw / 2 - 10) & (np.abs(centers[:, 1] - c[1]) < ch / 2 - 10)).sum()
                  for c in centers]
        k = int(np.argmax(inside))
        sel = (np.abs(centers[:, 0] - centers[k, 0]) < cw / 2 - 10) & (np.abs(centers[:, 1] - centers[k, 1]) < ch / 2 - 10)
        cx, cy = centers[sel].mean(0)
    x1, y1 = np.clip(cx - cw / 2, 0, w - cw), np.clip(cy - ch / 2, 0, h - ch)
    return x1, y1, x1 + cw, y1 + ch


def demo_panel(det, gt, fname, cond, title, out_name, highlight=None):
    d = det[(det["image"] == fname) & (det["condition"] == cond)]
    persons = gt[fname][0].numpy()
    miss = missed_gt(d, persons)
    img = Image.open(image_path("test", cond, fname)).convert("L")
    w, h = img.size
    allb = np.vstack([persons, d[["x1", "y1", "x2", "y2"]].to_numpy()]) if len(d) else persons
    focus = None
    if highlight is not None:
        focus = d[d["det_id"] == highlight][["x1", "y1", "x2", "y2"]].to_numpy()[0]
    cx1, cy1, cx2, cy2 = crop_box(allb, w, h, focus)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, mode in zip(axes, ["plain", "b4", "qarl"]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xlim(cx1, cx2); ax.set_ylim(cy2, cy1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for p in persons:
            ax.add_patch(Rectangle((p[0] - 2, p[1] - 2), p[2] - p[0] + 4, p[3] - p[1] + 4, fill=False,
                                   ec="white", lw=0.6))
        for p in miss:
            ax.add_patch(Rectangle((p[0] - 3, p[1] - 3), p[2] - p[0] + 6, p[3] - p[1] + 6, fill=False,
                                   ec="white", lw=1.4, ls="--"))
        for _, r in d.iterrows():
            if mode == "plain":
                col, txt = "#33ccff", f"{r.score:.2f}"
            elif r["label"] == -1 or pd.isna(r[f"lab_{mode}"]):
                col, txt = "#aaaaaa", "ignored"
            else:
                col, txt = LCOL[r[f"lab_{mode}"]], ""
            lw = 2.6 if highlight is not None and r["det_id"] == highlight else 1.4
            ax.add_patch(Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fill=False, ec=col, lw=lw))
            if mode == "plain":
                ax.text(r.x1, r.y1 - 2, txt, color=col, fontsize=6.5, va="bottom", clip_on=True)
            if mode != "plain" and r["label"] == 0:
                ax.text(r.x2 + 1, r.y1, "x", color="white", fontsize=7, va="top", fontweight="bold", clip_on=True)
        ax.set_title({"plain": "Plain YOLOv8n (score >= 0.25)", "b4": "B4 MetaDetect labels",
                      "qarl": "QARL labels"}[mode], fontsize=10)
    handles = [Patch(fc="none", ec=LCOL["reliable"], lw=2, label="reliable"),
               Patch(fc="none", ec=LCOL["uncertain"], lw=2, label="uncertain"),
               Patch(fc="none", ec=LCOL["unreliable"], lw=2, label="unreliable"),
               Line2D([], [], color="white", lw=1, label="ground truth person (white)"),
               Line2D([], [], color="black", lw=1.4, ls="--", label="missed person (dashed white)"),
               Line2D([], [], color="black", marker="$x$", lw=0, label="x = incorrect detection")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"{title}  [{fname}, {cond}, seed {SEED}, labels at the 90 % target; zoomed crop]", fontsize=9.5)
    fig.subplots_adjust(wspace=0.03)
    save(fig, out_name)


def select_demo(det, gt, oof):
    rng = np.random.default_rng(0)
    sel = []
    many = sorted(f for f, (p, _) in gt.items() if len(p) >= 3)
    for i, f in enumerate(rng.choice(many, 3, replace=False)):
        sel.append(("a", f"random_{i + 1}", str(f), "clean", None, "Random test image with >= 3 persons"))
    for cond, tag in [("low_contrast/severe", "low_contrast"), ("gaussian_noise/severe", "gaussian")]:
        d = det[(det["condition"] == cond) & det["lab_b4"].notna()]
        g = d.assign(dis=(d["lab_b4"] != d["lab_qarl"]).astype(int)).groupby("image").agg(
            dis=("dis", "sum"), n=("dis", "size")).reset_index()
        g = g.sort_values(["dis", "n", "image"], ascending=[False, False, True]).iloc[0]
        sel.append(("b", f"disagree_{tag}", g["image"], cond, None,
                    f"Most B4 / QARL label disagreements ({int(g['dis'])} of {int(g['n'])} detections)"))
    o = oof[oof["seed"] == SEED].merge(det[["image", "condition", "det_id", "lab_qarl"]],
                                       on=["image", "condition", "det_id"])
    fp = o[(o["lab_qarl"] == "reliable") & (o["label"] == 0)].sort_values(["qarl", "image"],
                                                                          ascending=[False, True]).iloc[0]
    sel.append(("c", "failure_confident_fp", fp["image"], fp["condition"], int(fp["det_id"]),
                f"Failure: most confident wrong 'reliable' QARL label (p = {fp['qarl']:.3f}, thick box)"))
    img = pd.read_csv(TABLES / f"img_test_clean_s{SEED}.csv").sort_values(["n_missed", "image"],
                                                                          ascending=[False, True]).iloc[0]
    sel.append(("c", "failure_missed", img["image"], "clean", None,
                f"Failure: most missed persons on clean ({int(img['n_missed'])} of {int(img['n_persons'])})"))
    return sel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(REL / "oof_test.csv")
    gt = load_gt("test")
    det = load_det(CONDITIONS)
    sel = select_demo(det, gt, oof)
    pd.DataFrame(sel, columns=["rule", "name", "image", "condition", "det_id", "title"]).to_csv(
        OUT / "demo_selection.csv", index=False)
    fig_corruption_grid(sel[0][2])
    fig_e1()
    fig_condition(oof)
    fig_reliability(oof)
    fig_pi()
    for rule, name, f, cond, hl, title in sel:
        demo_panel(det, gt, f, cond, title, f"demo_{rule}_{name}.png", highlight=hl)


if __name__ == "__main__":
    main()
