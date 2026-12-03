# Progress Log

Running log of what was done, why, and the results. Used as the source for weekly / round reports.
Repository: https://github.com/serr344/reliability-aware-thermal-detection-edge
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

- What the proposal fixes vs. what we chose: Sec. 9 specifies *which* detector settings are tuned (input size, batch size, learning rate, checkpoint), that tuning uses only the training hold-out, and that the result is fixed across seeds. The concrete search space below (lr0 0.005/0.01/0.02, imgsz 640/800, batch 16/8), the optimizer (SGD), 100 epochs, and the checkpoint criterion (Ultralytics fitness) are our implementation choices, not values from the proposal.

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

**Decision (2026-11-30):** imgsz 800, batch 8, SGD, lr0 0.01, 100 epochs, `best.pt` by hold-out fitness — fixed for all seeds. Rationale: clearest hold-out gain; the detector is shared by all reliability methods, so further tuning has low value for the main QARL vs. MetaDetect comparison; the Pi 5 cost of 800 px is measured in E6.

## 2026-11-30 (Mon) — Final detector, repeated seeds

| Seed | Run folder | Best epoch | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| 42 | `yolov8n_hp_SGD_img800_b8_lr0.01_s42` | 73 | 0.915 | 0.867 | 0.924 | 0.520 |
| 123 | `yolov8n_final_SGD_img800_b8_lr0.01_s123` | 84 | 0.892 | 0.876 | 0.918 | 0.519 |
| 2026 | `yolov8n_final_SGD_img800_b8_lr0.01_s2026` | 88 | 0.910 | 0.877 | 0.926 | 0.519 |
| **mean ± sd** | | | 0.906 ± 0.012 | 0.873 ± 0.006 | 0.923 ± 0.004 | 0.519 ± 0.001 |

(Hold-out metrics. Seed 42's score was also used for selection and may be slightly optimistic; seeds 123/2026 are unbiased.)
- Seed-to-seed difference in mAP50-95 is ≈0.001, which suggests the ≤0.004 learning-rate differences at 640 px are close to noise level.

## 2026-12-03 (Thu) — LR sensitivity check, final detector settings confirmed

### LR sensitivity check at 800 px (seed 42; started 2026-11-30, interrupted at epoch 24, resumed and completed 2026-12-03)
| imgsz | batch | lr0 | Best epoch | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| 800 | 8 | 0.01 (selected) | 73 | 0.915 | 0.867 | 0.924 | 0.520 |
| 800 | 8 | 0.005 | 80 | 0.908 | 0.885 | 0.933 | 0.528 |

Pre-set switching rule (decided before the result): switch only if mAP50-95 ≥ 0.530 (+0.01 over the selected run). Result +0.008 is below the threshold, so lr0 = 0.01 is kept. The small gain is noted as a limitation/sensitivity result.

### Synthetic degradation pilot (`src/corrupt.py`, `src/pilot_eval.py`, Sec. 6.2)
- Implemented the 5 corruptions × 3 levels of proposal Table 1 (Gaussian noise σ 5/15/25; motion blur 3/7/11 px, angle from {0°,45°,90°,135°}; low contrast α .75/.50/.25; low resolution .75/.50/.25× area-down + bilinear-up; impulse noise 0.5/1/2 %). Per-image fixed seed (hash of filename, corruption, level); PNG output to avoid JPEG re-compression; labels copied unchanged.
- Training-only pilot: corrupted the training **hold-out** (val/test untouched) and evaluated the seed-42 detector (imgsz 800).

| Corruption | Mild | Moderate | Severe |
|---|---|---|---|
| Gaussian noise | 0.477 (91 %) | 0.215 (41 %) | 0.076 (14 %) |
| Motion blur | 0.499 (95 %) | 0.325 (62 %) | 0.105 (20 %) |
| Low contrast | 0.516 (99 %) | 0.485 (93 %) | 0.387 (74 %) |
| Low resolution | 0.501 (96 %) | 0.457 (87 %) | 0.272 (52 %) |
| Impulse noise | 0.002 (0 %) | 0.000 (0 %) | 0.000 (0 %) |

(mAP50-95 on hold-out, % of clean = 0.524.)
- Visual inspection alone underestimated severity: persons are ≈10×12 px, so blur/downsampling that looks mild at scene level strongly affects detection.
- Four corruptions show a monotonic severity progression and are kept as in Table 1.
- Impulse noise collapses detection already at 0.5 %. Diagnosis on one hold-out image (4 persons): clean → 3/4 persons found; impulse 0.5 % → 9 detections, **none** on a real person, all 4 persons missed. Persons in HIT-UAV are tiny warm blobs (≈7×16 px), so isolated black/white pixels resemble person-like points and real persons are no longer separable. This is a genuine detector failure, not a pipeline bug (images and labels verified).
- **Deviation from proposal Table 1 (decided 2026-12-03):** impulse levels lowered 10× to 0.05 / 0.1 / 0.2 %, because all three planned levels give ≈0 % of clean mAP, leaving no severity progression and almost no correct detections for reliability evaluation. Allowed by Table 1 ("settings frozen after a training-only pilot"); the original result is reported as a pilot finding.
- Re-run pilot with lowered impulse levels: mild 0.462 (88 %), moderate 0.371 (71 %), severe 0.141 (27 %) mAP50-95 — a usable monotonic progression. **Table 1 settings frozen** (four corruptions as planned, impulse at 0.05/0.1/0.2 %).
- Full generation (`py src/corrupt.py`): 15 conditions × (val 290 + test 579) = 13,035 corrupted images in `data/corrupted/<corruption>/<level>/`, ≈2.0 GB. Verified: image/label counts per condition, labels identical to clean, image size preserved, impulse pixel counts as expected.

### E1 (preliminary, official val): clean vs. degraded detection (`src/eval_detector.py`)
3 final detectors (seeds 42/123/2026), imgsz 800, conf 0.001 for mAP. Test split untouched; nothing was tuned on these numbers.
Clean val: mAP50 0.922 ± 0.008, mAP50-95 **0.518 ± 0.008** (hold-out: 0.519 ± 0.001 → no sign of over-fitting to the hold-out).

mAP50-95, mean ± sd over seeds (% of clean):

| Corruption | Mild | Moderate | Severe |
|---|---|---|---|
| Gaussian noise | 0.463 ± 0.010 (90 %) | 0.174 ± 0.028 (34 %) | 0.045 ± 0.029 (9 %) |
| Motion blur | 0.492 ± 0.008 (95 %) | 0.305 ± 0.002 (59 %) | 0.101 ± 0.006 (19 %) |
| Low contrast | 0.511 ± 0.006 (99 %) | 0.485 ± 0.007 (94 %) | 0.353 ± 0.011 (68 %) |
| Low resolution | 0.498 ± 0.006 (96 %) | 0.461 ± 0.007 (89 %) | 0.261 ± 0.013 (50 %) |
| Impulse noise | 0.456 ± 0.004 (88 %) | 0.367 ± 0.017 (71 %) | 0.151 ± 0.020 (29 %) |

Observations:
- Every corruption degrades monotonically with severity; at severe level detection keeps 9–68 % of clean mAP50-95, in line with the 30–60 % range reported by Michaelis et al. (2019) for corrupted RGB detection.
- Hardest: Gaussian noise (9 % at severe) and motion blur (19 %), the latter being the held-out corruption in E7. Mildest: low contrast (68 %).
- Val results closely reproduce the hold-out pilot (e.g. impulse 88/71/29 % vs. 88/71/27 %), so the pilot was representative.
- Seed variability grows sharply under noise (Gaussian severe mAP50 sd 0.083 vs. 0.008 clean): identically trained detectors diverge under shift, supporting repeated seeds and per-detection reliability estimation.
- Under noise, recall falls much more than precision (seed 42, Gaussian severe: P 0.49, R 0.22 at max-F1) → many persons are missed outright, which no detection-level reliability score can flag (stated limitation, Sec. 8.1).
- P/R here are at Ultralytics' max-F1 confidence; operating-point P/R at conf 0.25 and missed-person counts will follow with our own matching code.




### Next steps
1. Fix detector hyperparameters, then train seeds 123 and 2026.
2. Synthetic degradation pipeline (Table 1: Gaussian noise, motion blur, low contrast, low resolution, impulse noise; 3 levels each), with a training-only visual pilot.
3. NMS-free export + external NMS with candidate tracking for MetaDetect features.
