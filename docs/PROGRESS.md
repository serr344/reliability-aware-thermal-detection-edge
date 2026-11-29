# Progress Log

Running log of what was done, why, and the results. Used as the source for weekly / round reports.
Proposal reference: *Research_Proposal_Revised.pdf* (sections cited as "Sec. N").

---

## 2026-11-29 (Sun) — Repo setup, data preparation, first detector runs

### 1. Repository
- Created `reliability-aware-thermal-detection-edge/` with a minimal layout (`data/`, `src/`, `runs/`); folders are added as needed.
- `.gitignore` excludes data, runs, and weights (`*.pt`, `*.onnx`).
- Environment: Windows, Python 3.13.7, PyTorch 2.14.1 + CUDA 13.0, Ultralytics 8.4.178, GPU: RTX 3050 Ti Laptop (4 GB).

### 2. Dataset preparation (`src/prepare_person.py`, Sec. 7)
- Source: HIT-UAV v1.2.1, `normal_json` (axis-aligned boxes, COCO-style JSON; key is `annotation`, not `annotations`).
- Classes in raw data: Person (0), Car, Bicycle, OtherVehicle, DontCare. Only **Person** is kept; person-free images are kept as background. DontCare boxes stay in the raw JSON for later matching.
- Conversion: pixel `[x, y, w, h]` → normalised YOLO `[xc, yc, w, h]`; images are 640 × 512.
- A **fixed 10 % training hold-out** (stratified by day/night, split seed 42) is used only for detector selection. Official **val** is reserved for reliability fitting, official **test** for final evaluation (no detector training or tuning on either).

| Split | Images | Person boxes | Person-free images | Night images* |
|---|---|---|---|---|
| train | 1826 | 7818 | 767 | 1251 |
| holdout | 203 | 715 | 97 | 139 |
| val | 290 | 1168 | 119 | 195 |
| test | 579 | 2611 | 224 | 396 |
| **total** | **2898** | **11312** | 1207 | 1981 |

Person box totals match the raw annotations exactly (train + holdout = 8533, val = 1168, test = 2611).
\*Night = filename prefix `1_` (assumption, to be confirmed against the HIT-UAV paper).

### 3. Detector training (`src/train.py`, Sec. 6.1, 9)
- COCO-pretrained YOLOv8n, fine-tuned on train, validated on hold-out; 100 epochs; `best.pt` selected by hold-out fitness (0.1·mAP50 + 0.9·mAP50-95).
- Seeds per proposal: 42, 123, 2026. Hyperparameter selection is done with seed 42 only, then fixed across seeds.
- Optimizer set explicitly to SGD (Ultralytics `optimizer=auto` silently ignores `lr0`).
- Issues fixed: Windows dataloader multiprocessing error (added `if __name__ == "__main__"` guard); Ultralytics nesting output dirs (absolute project path).

**Hyperparameter search on hold-out (seed 42, SGD, 100 epochs)**

| Run | imgsz | batch | lr0 | Best epoch | P | R | mAP50 | mAP50-95 | Train time |
|---|---|---|---|---|---|---|---|---|---|
| base | 640 | 16 | 0.01 | 75 | 0.903 | 0.859 | 0.922 | 0.502 | 36 min |
| hp | 640 | 16 | 0.005 | 85 | 0.921 | 0.859 | 0.926 | 0.506 | 36 min |
| hp | 640 | 16 | 0.02 | 81 | 0.903 | 0.849 | 0.913 | 0.502 | 37 min |
| hp | 800 | 8 | 0.01 | 73 | 0.915 | 0.867 | 0.924 | **0.520** | 59 min |

Observations:
- Learning rate has little effect at 640 (differences ≤ 0.004 mAP50-95, within single-seed noise).
- 800 px input gives the clearest gain (+0.018 mAP50-95), consistent with very small person boxes (≈10 × 12 px) at 60–130 m altitude. Note that batch also changed (16 → 8), so the effect is not purely input size.
- Mild overfitting after ~70 epochs (val box loss plateaus while train loss keeps falling); `best.pt` handles this.
- mAP50-95 ≈ 0.50 is expected for tiny boxes: a few pixels of offset strongly reduces IoU at high thresholds.

**Decision:** _pending_ — 800 px improves accuracy but costs ≈1.5× compute per frame on Raspberry Pi 5.

### Next steps
1. Fix detector hyperparameters, then train seeds 123 and 2026.
2. Synthetic degradation pipeline (Table 1: Gaussian noise, motion blur, low contrast, low resolution, impulse noise; 3 levels each), with a training-only visual pilot.
3. NMS-free export + external NMS with candidate tracking for MetaDetect features.
