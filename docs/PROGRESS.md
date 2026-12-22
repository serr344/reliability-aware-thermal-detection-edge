# Progress Log

Running log of what was done, why, and the results. Used as the source for weekly / round reports.
Repository: https://github.com/serr344/reliability-aware-thermal-detection-edge
Proposal reference: *Research_Proposal_Revised.pdf* (sections cited as "Sec. N").

## Status at a glance (as of 2026-12-22)

| Proposal step | Status | Evidence |
|---|---|---|
| Data: HIT-UAV Person, official splits + training hold-out (Sec. 7) | ✅ done | `src/prepare_person.py`, split table below |
| Detector: YOLOv8n fine-tuned, 3 seeds (Sec. 6.1, 9) | ✅ done | hold-out mAP50-95 0.519 ± 0.001 |
| Synthetic degradations, 5 × 3, training-only pilot (Sec. 6.2, Table 1) | ✅ done, settings frozen | `src/corrupt.py`, pilot tables |
| E1 clean vs. degraded detection | ✅ done (val preliminary; test final: mAP + P/R at 0.25) | `src/eval_detector.py --split test`, `runs/eval/e1_test_summary.csv` |
| External NMS with suppressed candidates (Sec. 6.3) | ✅ done (verified vs. Ultralytics on the whole val split, FP32 and INT8) | `src/detections.py`, `src/check_nms.py`, `src/check_nms_int8.py` |
| Matching + shared detection table, val, 16 conditions × 3 seeds (Sec. 6.3–6.4) | ✅ done | `src/match.py`, `runs/tables/` |
| MetaDetect features (B4) (Sec. 6.3) | ✅ done | `src/features.py`, `runs/features/meta_val.csv` |
| Reliability fitting (grouped CV), B1 vs. B4 | ✅ done (val + test) | `src/reliability.py`, `runs/reliability/` |
| QARL features (quality + local contrast), B6, QARL | ✅ done (val + test) | `src/quality.py`, `src/reliability.py` |
| Statistics (bootstrap / permutation), thresholds, calibration, B2 | ✅ done (val + test) | `src/stats.py`, `src/thresholds.py` |
| E5 day / night | ✅ done (val + test) | `src/daynight.py`, `runs/reliability/daynight_val.csv` |
| E7 motion blur held out | ✅ done (val + test) | `src/e7_motion_blur.py`, `src/e7_test.py`, `runs/reliability/e7/` |
| Risk–coverage curves, AURC (Sec. 8.3) | ✅ done (val + test) | `src/risk_coverage.py`, `runs/reliability/aurc_*.csv` |
| D-ECE (detection-conditioned calibration) | ✅ done (val + test) | `src/dece.py`, `runs/reliability/dece_val.csv` |
| QARL features, gradient boosting, thresholds, baselines B1–B6 (Sec. 4, 6.3–6.5) | ✅ done (B1–B4, B6; B5 optional, not run) | rows above |
| INT8 export + Raspberry Pi 5: smoke test (NMS-free ONNX, FP32 / INT8 run on the Pi) | ✅ done | `src/export_edge.py`, `src/edge_infer.py`, `src/pi_smoke.py` |
| E4: INT8 detections on the Pi (val, 16 conditions × 3 seeds) | ✅ done | `src/pi_detect.py`, `runs/int8/pi_out/` |
| E4: INT8 labelling, features, reliability, comparison with FP32 | ✅ done (val) | `src/label_edge.py`, `--precision int8`, `src/e4_compare.py`, `runs/int8/` |
| E6 edge efficiency (Pi 5, FP32 / INT8, stage timing, memory, sizes) | ✅ done | `src/pi_bench.py`, `runs/edge/bench/` |
| E8 sensitivity: 95 % target, matching IoU 0.3 | ✅ done (val) | `thresholds.py --target-high 0.95`, `runs/e8_iou03/` |
| E8 sensitivity: confidence 0.01 | ✅ done (val) | `match.py --conf 0.01 --run e8_conf001`, `runs/e8_conf001/` |
| Final test run (FP32), frozen protocol: E1, E2, E3, ECE / D-ECE, thresholds, E5 | ✅ done (test) | `src/final_test.py`, `runs/reliability/*_test*` |
| B3 MC Dropout (dropout detector, T = 10), val + test, 3 seeds | ✅ done | `src/b3_train.py`, `src/b3_mc.py`, `src/b3_reliability.py`, `runs/b3/` |

### Code map
| File | Purpose |
|---|---|
| `src/prepare_person.py` | HIT-UAV → YOLO format (Person only), fixed training hold-out, `data.yaml` |
| `src/train.py` | YOLOv8n training per seed; selection on hold-out only |
| `src/corrupt.py` | Table 1 corruptions (5 × 3) for val/test; `--pilot` preview grids |
| `src/pilot_eval.py` | Training-only severity pilot on the corrupted hold-out |
| `src/eval_detector.py` | E1 mAP (Ultralytics, conf 0.001): 3 seeds × clean + 15 conditions; `--split val` (preliminary) or `test` |
| `src/raw_output_test.py` | One-off check that raw (pre-NMS) output + coordinate mapping match Ultralytics |
| `src/detections.py` | Raw candidates + external greedy NMS that records each kept box's suppressed candidates |
| `src/check_nms.py` | External NMS vs. Ultralytics `predict()` on a whole split |
| `src/check_nms_int8.py` | Our NMS vs. Ultralytics NMS on the same INT8 raw outputs |
| `src/features.py` | MetaDetect features (46 per detection) from the candidate groups |
| `src/reliability.py` | Grouped nested-CV gradient boosting; out-of-fold reliability scores and per-condition AUROC |
| `src/quality.py` | Global quality (blur, noise, contrast) and local ring-contrast features |
| `src/stats.py` | Paired group bootstrap / permutation test, ECE |
| `src/thresholds.py` | τhigh / τlow selection and three-level label metrics |
| `src/daynight.py` | E5: detection and reliability metrics per day / night subset (no refit) |
| `src/dece.py` | D-ECE: calibration error binned by probability, box location and box scale |
| `src/export_edge.py` | Laptop: NMS-free ONNX export (FP32), static INT8 quantisation (ONNX Runtime), checks, Pi bundle |
| `src/edge_infer.py` | PyTorch-free inference (ONNX Runtime + NumPy + OpenCV): letterbox, raw candidates, greedy NMS with candidate groups |
| `src/pi_smoke.py` | Pi: runs FP32 / INT8 on the bundle images, compares with the laptop and with each other, rough timing |
| `src/pack_val_images.py` | Packs the val images (clean + 15 conditions) into one tar for the Pi |
| `src/pi_detect.py` | Pi: INT8 detector + greedy NMS on val, 16 conditions × 3 seeds, resumable (E4) |
| `src/label_edge.py` | E4: labels the Pi INT8 detections with the FP32 matching code → `runs/int8/tables/`; E8: `--from-tables fp32 --match-iou 0.3` relabels the FP32 detections; P/R vs. main FP32 |
| `src/paths.py` | Output folders per run (`fp32` → `runs/…`; `int8`, `e8_iou03`, `e8_conf001` → `runs/<run>/…`); used by `--run` (alias `--precision`) in features, quality, reliability, stats, thresholds, dece |
| `src/edge_features.py` | NumPy / OpenCV versions of the MetaDetect and QARL features for the Pi (no pandas) |
| `src/check_edge_features.py` | Checks `edge_features.py` against `runs/<precision>/features/*.csv` (identical) |
| `src/fit_deploy.py` | E6: tunes one B4 and one QARL model on all val detections of seed 42, saves the training matrix for the Pi |
| `src/pi_bench.py` | E6 (Pi): per-stage timing of detector + reliability layer, peak memory, temperature, model sizes |
| `src/e4_compare.py` | E4: FP32 vs. INT8 AUROC / ECE per method, gap changes with a shared-weight image bootstrap, score discretisation |
| `src/e7_motion_blur.py` | E7: reliability models, B2 temperature and thresholds fitted without motion blur, evaluated on motion blur |
| `src/match.py` | One-to-one matching (IoU ≥ 0.5) → per-detection table + per-image missed persons; `--all` for 16 conditions × 3 seeds |
| `src/final_test.py` | Final test run: final models fitted on all val, val thresholds with minimum support, test labels and metrics |
| `src/b3_train.py` | B3: YOLOv8n with head dropout, trained like the main detector |
| `src/b3_mc.py` | B3: T-pass MC Dropout inference, per-anchor mean / std, same NMS and matching, MC features |
| `src/b3_reliability.py` | B3: gradient boosting on MC features (val OOF + test) and comparison with B1 / B4 / QARL |
| `src/risk_coverage.py` | Risk–coverage curves and AURC per method (ties accepted together), figure per split |
| `src/e7_test.py` | E7 on test: models, temperature and thresholds from val without motion blur, evaluated on test motion blur |

### Deviations from the proposal and open assumptions
- **Impulse noise levels** lowered 10× (0.05 / 0.1 / 0.2 % instead of 0.5 / 1 / 2 %) after the training-only pilot — see 2026-12-03.
- **Concrete detector search space** (lr0, imgsz, batch values, SGD, 100 epochs, fitness criterion) is our choice; the proposal only fixes which settings are tuned and on which data.
- **Night/day split** inferred from filename prefix (`0_` = day, `1_` = night). The dataset README does not define the prefix; visual check of val images (`0_`: sun-heated surfaces with tree shadows; `1_`: uniform cool background, bright persons) supports it (2026-12-09). Treated as an assumption.
- **Preliminary E1 P/R** were Ultralytics max-F1 values; operating-point P/R at conf 0.25 from our own matching are now available (2026-12-07).
- **Motion blur use (clarified after Round 1 feedback):** the main reliability models are fitted on all five corruptions (Sec. 9); only E7 refits/tunes/thresholds without motion blur and then tests on it. The Round 1 report wording suggested motion blur was excluded everywhere; this was imprecise.
- **YOLOv8 adaptation of MetaDetect (Revision Note 7):** YOLOv8 has no separate objectness score and we use a single class, so MetaDetect's objectness and class-probability channels collapse into one person score; only score, box geometry and candidate-group statistics are used. Dropout-based features are not applicable (non-dropout detector).
- **Our implementation choices in reliability fitting:** condition-balanced sample weights and tuning by the equal average of per-condition AUROC; grid depth 2/3/4, lr 0.02/0.05/0.1, min leaf 20/50, 400 iterations; 3 inner folds; ECE with 15 equal-width bins. The proposal fixes which settings are tuned, not their values.
- **DontCare rule:** an unmatched detection is *ignored* if ≥ 50 % of its area lies inside a DontCare box (intersection over detection area). The 50 % threshold is our choice.
- **D-ECE binning (our choice; the proposal fixes only that bins are prespecified and shared):** probability 5 equal-width bins × box-centre x 3 × box-centre y 3 × box scale √area 3 (edges = tertiles of all val detections, 12.1 / 16.8 px) = 135 bins. For INT8 (E4) the edges are the tertiles of the INT8 detections (11.9 / 16.4 px); the small difference is ignored. E8: matching IoU 0.3 uses the same detections (12.1 / 16.8 px); confidence 0.01 has many more small boxes, so its edges are 6.3 / 9.6 px.
- **Edge runtime and INT8 scheme (our choice):** ONNX Runtime (CPU) for both FP32 and INT8 (same backend, Sec. 6.6). Static INT8, QDQ format, per-channel int8 weights, uint8 activations, MinMax calibration on 200 random training images (seed 0). All learned convolutions are INT8; the detection head's fixed decoding stays FP32 (DFL convolution with fixed weights 0..15, box decoding, final concat of pixel boxes with [0, 1] scores).
- **E6 timing setup (our choices):** 100 random val images per condition (seed 0, the same images for every condition and precision) × 16 conditions = 1,600 images per precision, after 10 warm-up images; detector seed 42 only (the seed does not change the network). The timed B4 / QARL classifiers are one deployable model each, tuned (same grid and grouped inner 3-fold CV) and fitted on all val detections of seed 42; they are used only for timing, never for reliability metrics. Fitted on the Pi itself from the saved training matrix, so laptop and Pi scikit-learn versions need not match. Classifier prediction runs with one OpenMP thread (with all threads its p95 was ≈ 84 ms in a cloud test because it competes with the ONNX Runtime threads). Peak memory = peak resident set size of the whole Python process (`ru_maxrss`).
- **Candidate pool for MetaDetect features** = all raw boxes with score ≥ the detection confidence (0.25 main; 0.01 in E8), the kept box counted in its group.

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
\*Night = filename prefix `1_` (assumption supported by a visual check, see Deviations).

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

## 2026-12-03 (Thu) — LR sensitivity check, corruption pipeline, preliminary E1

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
- Fix during this step: Ultralytics requires a `train:` key in every data YAML even for validation; added to the clean-val YAML and to the 15 corrupted-condition YAMLs (patched in place, images not regenerated). No earlier result was affected.

## 2026-12-04 (Fri) — Raw detector output and external NMS (Sec. 6.3)

### Raw-output check (`src/raw_output_test.py`)
Goal: confirm we can read the detector's output *before* NMS and map it to original image coordinates, so the NMS can be done externally.
- Test image (val, used only for code verification): `0_100_30_0_03306.jpg`, 7 annotated persons.
- Letterbox: 512 × 640 → 640 × 800 (scale 1.25, no padding needed since both sides are multiples of 32).
- Raw output shape `(1, 5, 10500)`: per candidate cx, cy, w, h, person score; 10,500 candidates from the three detection scales.
- Score distribution: 149 candidates > 0.001, 47 > 0.25 — almost all candidates are background.
- Plain NMS (conf 0.25, IoU 0.70) on our raw output vs. Ultralytics `predict()`: same 8 boxes, **max coordinate difference 0.00 px** → raw extraction and coordinate mapping verified.

### External NMS with candidate groups (`src/detections.py`)
- `raw_candidates()`: all candidates in original 640 × 512 pixels.
- `greedy_nms()`: standard greedy NMS (IoU 0.70) that, for each kept box, records its **group** — the kept box plus every candidate it suppressed — with their scores and IoUs to the kept box. These groups are the input for the MetaDetect features.
- Verification on the same image: 47 candidates ≥ 0.25 → 8 kept boxes; group sizes sum to 47 (no candidate lost); kept boxes identical to Ultralytics.

| Kept score | Group size | Candidate scores min / mean / max | Candidate IoU min / mean | Manual match (IoU ≥ 0.5) |
|---|---|---|---|---|
| 0.747 | 4 | 0.313 / 0.620 / 0.747 | 0.90 / 0.96 | ✓ (IoU 0.63) |
| 0.714 | 5 | 0.370 / 0.563 / 0.714 | 0.83 / 0.92 | ✓ (0.80) |
| 0.692 | 7 | 0.603 / 0.646 / 0.692 | 0.93 / 0.95 | ✓ (0.80) |
| 0.674 | 7 | 0.287 / 0.541 / 0.674 | 0.89 / 0.95 | ✗ no person |
| 0.598 | 6 | 0.360 / 0.510 / 0.598 | 0.92 / 0.95 | ✗ no person |
| 0.589 | 5 | 0.298 / 0.479 / 0.589 | 0.87 / 0.93 | ✓ (0.60) |
| 0.481 | 6 | 0.282 / 0.402 / 0.481 | 0.80 / 0.92 | ✓ (0.73) |
| 0.459 | 7 | 0.305 / 0.387 / 0.459 | 0.85 / 0.92 | ✓ (0.64) |

Manual matching on this image: 6 TP, 2 FP, 1 missed person (precision 0.75, recall 0.86 at conf 0.25).

Observations (single image — illustrative only, not a result):
- **Confidence alone does not separate correct from incorrect detections:** a false positive (0.674) scores higher than three true positives (0.589, 0.481, 0.459). This is the problem stated in Sec. 2.
- The two false positives have candidate groups that look like those of true positives (similar group size, score spread, IoU). If this holds at scale, detector/NMS-only features (B4, MetaDetect) cannot catch such errors, which is the motivation for adding image-quality and local thermal-contrast features (QARL). To be tested on thousands of detections.
- A "false positive" could also be an unannotated person; label noise is noted as a limitation.

## 2026-12-06 (Sun) — Round 1 progress report
- Round 1 progress report (5 pages) written from this log and submitted.

## 2026-12-07 (Mon) — Matching and shared detection table (Sec. 6.3–6.4)

### Matching (`src/match.py`)
- Per image: raw candidates → external greedy NMS (conf 0.25, IoU 0.70) → one-to-one matching by descending score.
  - **correct (1):** best still-unmatched Person box with IoU ≥ 0.5
  - **incorrect (0):** duplicate (IoU ≥ 0.5 only with an already matched person) or no person
  - **ignored (−1):** unmatched and ≥ 50 % inside a DontCare box (val has only 7 DontCare boxes)
  - **missed:** persons with no matched detection (counted per image; no row, since there is no detection to score)
- Ground truth read from the raw JSON (Person + DontCare), not from YOLO labels.
- Output per split / condition / seed: `runs/tables/det_*.csv` (one row per detection: score, box, label, match IoU, candidate group scores/IoUs) and `runs/tables/img_*.csv` (persons, detections, correct, missed); summary in `runs/tables/summary_val.csv`.
- Sanity check enforced in code: correct + missed = persons, for every table. Passed for all 48 tables.
- Runtime for all 48 tables < 10 min on the laptop GPU.

### Results (val, conf 0.25, matching IoU 0.5; counts = mean over 3 seeds, metrics = mean ± sd)

| Condition | Detections | Correct | Incorrect | Missed | Precision | Recall | B1 AUROC (raw score) |
|---|---|---|---|---|---|---|---|
| clean | 1290 | 1066 | 221 | 102 | 0.828 ± 0.005 | 0.913 ± 0.013 | 0.907 ± 0.007 |
| gaussian_noise/mild | 1212 | 986 | 224 | 182 | 0.815 ± 0.010 | 0.844 ± 0.008 | 0.880 ± 0.009 |
| gaussian_noise/moderate | 637 | 390 | 245 | 778 | 0.640 ± 0.128 | 0.334 ± 0.070 | 0.759 ± 0.031 |
| gaussian_noise/severe | 183 | 105 | 76 | 1063 | 0.633 ± 0.101 | 0.090 ± 0.066 | 0.696 ± 0.092 |
| motion_blur/mild | 1210 | 1027 | 180 | 141 | 0.851 ± 0.002 | 0.880 ± 0.013 | 0.887 ± 0.014 |
| motion_blur/moderate | 987 | 812 | 173 | 356 | 0.824 ± 0.001 | 0.695 ± 0.015 | 0.791 ± 0.016 |
| motion_blur/severe | 674 | 441 | 232 | 727 | 0.656 ± 0.029 | 0.378 ± 0.010 | 0.663 ± 0.014 |
| low_contrast/mild | 1242 | 1051 | 188 | 117 | 0.848 ± 0.002 | 0.900 ± 0.006 | 0.897 ± 0.006 |
| low_contrast/moderate | 1150 | 992 | 156 | 176 | 0.865 ± 0.012 | 0.849 ± 0.004 | 0.878 ± 0.002 |
| low_contrast/severe | 748 | 662 | 84 | 506 | 0.888 ± 0.016 | 0.567 ± 0.050 | 0.751 ± 0.041 |
| low_resolution/mild | 1213 | 1037 | 174 | 131 | 0.856 ± 0.002 | 0.888 ± 0.008 | 0.890 ± 0.005 |
| low_resolution/moderate | 1147 | 984 | 161 | 184 | 0.860 ± 0.008 | 0.842 ± 0.010 | 0.867 ± 0.025 |
| low_resolution/severe | 834 | 685 | 148 | 483 | 0.823 ± 0.021 | 0.587 ± 0.018 | 0.745 ± 0.030 |
| impulse_noise/mild | 1490 | 988 | 499 | 180 | 0.666 ± 0.033 | 0.846 ± 0.018 | 0.920 ± 0.010 |
| impulse_noise/moderate | 1841 | 868 | 971 | 300 | 0.474 ± 0.045 | 0.743 ± 0.027 | 0.906 ± 0.023 |
| impulse_noise/severe | 2883 | 532 | 2348 | 636 | 0.200 ± 0.075 | 0.456 ± 0.060 | 0.822 ± 0.014 |

Total over 48 tables: **37,881 correct** and **18,238 incorrect** detections.

Observations:
- Clean operating point: P 0.828, R 0.913. Compared with the max-F1 values in E1 (P ≈ 0.91, R ≈ 0.87) the lower threshold keeps more boxes: higher recall, lower precision.
- In the first clean table (seed 42), 48 of 227 incorrect detections are duplicates; the rest are background boxes.
- **Raw-score reliability (B1 preview) drops with severity:** AUROC 0.907 clean → 0.663–0.751 at severe Gaussian noise, motion blur, low contrast and low resolution. This is the problem QARL targets.
- **Impulse noise creates many false positives** at conf 0.25 (severe: ≈ 2,350 incorrect vs. 530 correct per seed; P 0.20), although its mAP drop was moderate. 11,454 of the 18,238 incorrect detections (63 %) come from impulse conditions. The primary effect averages the 16 conditions equally (Sec. 9), so evaluation is not dominated by impulse; class/condition balance during reliability training must be monitored.
- **Very few detections under severe Gaussian noise** (seed 2026: 31 detections, 9 incorrect; recall 0.019). Per-condition reliability metrics there will be noisy and must be reported with that caveat.
- Low contrast: precision rises with severity (0.848 → 0.888) while recall falls; the detector outputs fewer but more confident boxes.
- Seed variability is largest under Gaussian noise (moderate P sd 0.128, severe recall sd 0.066), consistent with E1.
- In the first clean table (seed 42), correct detections have larger candidate groups than incorrect ones (mean 7.1 vs. 3.9 candidates), a first sign that MetaDetect features carry signal.

## 2026-12-08 (Tue) — Round 1 feedback; external NMS checked on the whole val split

### Round 1 feedback (received 2026-12-08) — actions
- Matching, DontCare rule, per-condition correct/incorrect counts and P/R at conf 0.25: already done on 2026-12-07.
- Motion-blur use clarified (see Deviations & assumptions).
- External NMS checked at scale (below).
- Timeline with dates and drop order (B5 first, then B3) to be given in the Round 2 report; Raspberry Pi 5 is available, so an early FP32/INT8 smoke test is moved forward to 10–11 Dec.
- Round 2 (full report draft) due 22 Dec 2026.

### External NMS vs. Ultralytics on the whole val split (`src/check_nms.py`, seed 42)
Our kept boxes are paired with Ultralytics `predict()` boxes by IoU ≥ 0.9 (pairing by score order is unreliable because near-equal scores swap order).

| Condition | Images | Same box count | Ours | Ultralytics | Paired | Max \|Δscore\| | Max \|Δbox\| (px) |
|---|---|---|---|---|---|---|---|
| clean | 290 | 289 | 1279 | 1278 | 1278 | 0.00116 | 0.060 |
| gaussian_noise/severe | 290 | 289 | 181 | 182 | 181 | 0.00215 | 0.028 |
| motion_blur/moderate | 290 | 289 | 964 | 963 | 963 | 0.00137 | 0.185 |
| impulse_noise/severe | 290 | 282 | 4025 | 4016 | 4014 | 0.00168 | 0.669 |

- 6,436 of 6,449 of our boxes (99.8 %) have an Ultralytics partner; box coordinates agree within 0.7 px and scores within 0.002.
- 16 unpaired boxes in total: 11 have a score of 0.2500–0.2505, i.e. they sit exactly on the conf 0.25 threshold and flip because of the tiny score differences. The other 5 are in two impulse-severe images: two near-tie pairs (0.3409 vs 0.3406, 0.5134 vs 0.5134) where a slightly different box survives NMS, plus one extra box (0.27) in one of these images as a knock-on effect.
- Cause of the score differences: Ultralytics fuses Conv+BN layers in `predict()` and the GPU uses TF32 arithmetic, which changes scores in the third decimal. This is numerical noise, not a logic difference.
- Conclusion: the external NMS reproduces Ultralytics at scale; remaining differences are threshold ties. To be repeated for the INT8 model.

### MetaDetect features (`src/features.py`, B4)
- `detections.py` now also returns each candidate's box; `match.py` writes it as a `cand_boxes` column. All 48 tables were rebuilt (`--all --overwrite`); labels and counts are unchanged.
- Per detection, 46 features: kept box (score, x1, y1, x2, y2, area, perimeter, area/perimeter, number of candidates, `iou_pb` = max IoU with another kept box in the same image) and min / max / mean / std over its candidate group of score, IoU with the kept box, x1, y1, x2, y2, area, perimeter and area/perimeter (9 × 4 = 36). Dropout-based MetaDetect features are not used (non-dropout detector).
- DontCare-ignored detections are dropped. Output `runs/features/meta_val.csv`: **56,119 detections × 46 features** (37,881 correct, 18,238 incorrect).

### Reliability fitting: B1 vs. B4 on val (`src/reliability.py`)
Protocol (Sec. 6.4, 9): separate model per detector seed, trained on all 16 conditions of that seed (main models see all five corruptions; E7 comes later). Outer 5-fold CV grouped by original image (an image's clean and 15 corrupted copies are always in the same fold; fixed fold map, seed 0, shared by all methods and seeds, so comparisons are paired). Hyperparameters tuned by grouped 3-fold CV inside the outer-training part only, same grid for every learned method. B1 = raw detector score (not fitted); B4 = `HistGradientBoostingClassifier` on the 46 MetaDetect features. Metric: AUROC (correct vs. incorrect) per condition, equal average over the 16 conditions, then mean ± sd over seeds.

**Run 1** (grid: depth 2/3/4, lr 0.05/0.1, min leaf 20/50, 200 iterations; unweighted; tuning by pooled AUROC).
**Run 2** (changes decided before any QARL result and applied to every learned method — B4, B6, QARL):
1. *Condition-balanced sample weights* (every condition has the same total weight) and tuning by the equal average of per-condition AUROC, so training and model selection optimise the same quantity that is reported. Reason: 63 % of incorrect detections come from impulse noise, and in run 1 B4 was slightly below B1 on clean/mild conditions; the hypothesis was that impulse errors dominated training.
2. *Wider grid*: lr 0.02/0.05/0.1, 400 iterations (run 1 always chose the smallest lr, 0.05, at the grid edge).

| Condition | B1 | B4 run 1 | B4 run 2 | B4 − B1 (run 2) |
|---|---|---|---|---|
| clean | 0.907 | 0.894 | 0.891 | -0.016 |
| gaussian_noise/mild | 0.880 | 0.873 | 0.872 | -0.008 |
| gaussian_noise/moderate | 0.759 | 0.841 | 0.840 | +0.081 |
| gaussian_noise/severe | 0.696 | 0.833 | 0.835 | +0.139 |
| motion_blur/mild | 0.887 | 0.880 | 0.877 | -0.011 |
| motion_blur/moderate | 0.791 | 0.827 | 0.832 | +0.040 |
| motion_blur/severe | 0.663 | 0.695 | 0.692 | +0.029 |
| low_contrast/mild | 0.897 | 0.883 | 0.879 | -0.018 |
| low_contrast/moderate | 0.878 | 0.875 | 0.875 | -0.003 |
| low_contrast/severe | 0.751 | 0.801 | 0.802 | +0.051 |
| low_resolution/mild | 0.890 | 0.882 | 0.878 | -0.012 |
| low_resolution/moderate | 0.867 | 0.867 | 0.864 | -0.003 |
| low_resolution/severe | 0.745 | 0.792 | 0.792 | +0.047 |
| impulse_noise/mild | 0.920 | 0.941 | 0.937 | +0.017 |
| impulse_noise/moderate | 0.906 | 0.955 | 0.952 | +0.046 |
| impulse_noise/severe | 0.822 | 0.959 | 0.957 | +0.135 |
| **equal average, mean ± sd over seeds** | **0.829 ± 0.011** | 0.862 ± 0.010 | **0.861 ± 0.012** | +0.032 |

| Seed | B1 | B4 run 1 | B4 run 2 |
|---|---|---|---|
| 42 | 0.817 | 0.851 | 0.847 |
| 123 | 0.839 | 0.869 | 0.869 |
| 2026 | 0.831 | 0.867 | 0.866 |

Observations:
- **B4 beats B1 on the summary metric in every seed** (+0.030 to +0.036; 0.861 vs. 0.829). Candidate-group information adds to the raw score.
- The gain is concentrated where the raw score fails: severe Gaussian noise +0.139, severe impulse +0.135, moderate Gaussian +0.081, severe low contrast / low resolution ≈ +0.05. Motion blur gains least (+0.03 at severe).
- On clean and mild conditions B4 is 0.003–0.018 **below** B1, although the score is one of its features.
- **Run 2 did not change the results** (summary 0.861 vs. 0.862; clean −0.016 vs. −0.013). The impulse-dominance hypothesis is therefore not supported: the small loss on clean/mild data is not caused by condition imbalance. A likely explanation is that a single model fitted across all conditions trades a little within-condition ranking on easy conditions for large gains on hard ones; to be checked later (e.g. per-condition feature importance), not tuned away on val.
- Decision: keep the run-2 protocol for all learned methods, as decided in advance (it matches the reported metric). Run 2 chose lr 0.02 in most folds, again the smallest value; the grid is not widened further, to keep the budget fixed (noted as a limitation).
- Runtime of run 2: about 1 h for B4 (3 seeds × 5 outer folds × 18 grid points × 3 inner folds, 400 iterations).

### QARL features (`src/quality.py`) and first QARL / B6 results
Features (Sec. 6.3), from the grayscale image of each condition:
- Global, shared by all boxes of an image (B6 uses only these): `g_blur` = variance of the Laplacian; `g_noise` = std of (image − 3×3 median); `g_contrast` = std of intensities.
- Local, per box: `l_diff` = mean intensity inside the box − mean of the ring (box enlarged 1.5× around its centre, minus the box, clipped to the image); `l_absdiff` = |l_diff|.
- Output `runs/features/quality_val.csv` (56,119 rows). Class means: correct vs. incorrect `l_diff` 22.5 vs. 10.8; `g_noise` 2.6 vs. 4.8; `g_blur` 383 vs. 752 (the Laplacian variance also rises with noise).

`src/reliability.py` now fits B4, B6, MetaDetect + global (E3 middle step) and QARL with identical classifier, folds, condition-balanced weights and tuning grid; only the feature set differs. Saved out-of-fold predictions are reused (B4 was not refitted). Total runtime ≈ 30 min.

| Condition | B1 | B4 | B6 | MetaDetect + global | QARL | QARL − B4 |
|---|---|---|---|---|---|---|
| clean | 0.907 | 0.891 | 0.602 | 0.894 | 0.896 | +0.005 |
| gaussian_noise/mild | 0.880 | 0.872 | 0.626 | 0.876 | 0.874 | +0.002 |
| gaussian_noise/moderate | 0.759 | 0.840 | 0.539 | 0.843 | 0.844 | +0.004 |
| gaussian_noise/severe | 0.696 | 0.835 | 0.525 | 0.813 | 0.808 | -0.027 |
| motion_blur/mild | 0.887 | 0.877 | 0.594 | 0.877 | 0.877 | +0.001 |
| motion_blur/moderate | 0.791 | 0.832 | 0.569 | 0.829 | 0.832 | -0.000 |
| motion_blur/severe | 0.663 | 0.692 | 0.516 | 0.694 | 0.695 | +0.003 |
| low_contrast/mild | 0.897 | 0.879 | 0.476 | 0.884 | 0.885 | +0.006 |
| low_contrast/moderate | 0.878 | 0.875 | 0.559 | 0.873 | 0.873 | -0.002 |
| low_contrast/severe | 0.751 | 0.802 | 0.574 | 0.810 | 0.809 | +0.007 |
| low_resolution/mild | 0.890 | 0.878 | 0.587 | 0.878 | 0.880 | +0.002 |
| low_resolution/moderate | 0.867 | 0.864 | 0.596 | 0.863 | 0.862 | -0.001 |
| low_resolution/severe | 0.745 | 0.792 | 0.511 | 0.803 | 0.803 | +0.011 |
| impulse_noise/mild | 0.920 | 0.937 | 0.607 | 0.941 | 0.945 | +0.008 |
| impulse_noise/moderate | 0.906 | 0.952 | 0.565 | 0.955 | 0.960 | +0.008 |
| impulse_noise/severe | 0.822 | 0.957 | 0.560 | 0.959 | 0.965 | +0.007 |
| **equal average, mean ± sd over seeds** | 0.829 ± 0.011 | 0.861 ± 0.012 | 0.563 ± 0.010 | 0.862 ± 0.011 | 0.863 ± 0.011 | +0.002 |

| Seed | B1 | B4 | B6 | MetaDetect + global | QARL | QARL − B4 |
|---|---|---|---|---|---|---|
| 42 | 0.817 | 0.847 | 0.561 | 0.850 | 0.851 | +0.003 |
| 123 | 0.839 | 0.869 | 0.574 | 0.871 | 0.872 | +0.003 |
| 2026 | 0.831 | 0.866 | 0.555 | 0.865 | 0.866 | -0.000 |

Observations (val, out-of-fold; preliminary — no test-set results, no confidence intervals yet):
- **QARL vs. B4 (primary comparison): +0.002 on the summary metric** (0.863 vs. 0.861; per seed +0.004, +0.003, 0.000). On this first run the quality and local-contrast features add almost nothing on top of MetaDetect. Whether the difference is distinguishable from zero will be decided by the planned paired group bootstrap / permutation test.
- Per condition QARL − B4 is small (−0.002 to +0.011), except **severe Gaussian noise −0.027**, the condition with the fewest detections (seed 2026: 31) and therefore the noisiest AUROC.
- E3 split: global quality adds +0.001 (B4 → MetaDetect + global), local contrast another +0.001.
- **B6 (global quality only) ≈ 0.56.** Expected by design: all boxes of an image share the same global values, so B6 can only rank images, not boxes within an image; within a condition the global quality varies little.
- The local contrast is informative on its own (univariate AUROC of `l_diff` 0.668 averaged over conditions, 0.89 at severe impulse) but correlated with the detector score (Spearman 0.46), so most of its information is already captured by the score and the candidate group.
- This is reported as a (so far) negative result for the main hypothesis on val; the protocol is not changed in response to it.

### Statistical comparison and calibration (`src/stats.py`)
Out-of-fold val predictions from `reliability.py`; nothing is refitted. 288 of the 290 val images have at least one scored detection and form the resampling groups (each original image carries all its boxes, its 15 corrupted copies and all three seeds).

| Difference (equal average over 16 conditions, mean over seeds) | Estimate | 95 % CI (paired group bootstrap, 2,000) |
|---|---|---|
| **QARL − B4 (primary)** | **+0.0020** | **[−0.0021, +0.0061]** |
| B4 − B1 | +0.0321 | [+0.0221, +0.0418] |
| QARL − B1 | +0.0341 | [+0.0253, +0.0434] |
| MetaDetect + global − B4 | +0.0012 | [−0.0027, +0.0045] |

**Primary test:** two-sided paired group permutation test (10,000 exchanges), QARL − B4 = +0.0020, **p = 0.41**. On val, QARL does not differ detectably from MetaDetect in AUROC. B4 and QARL both clearly beat the raw score (intervals far from 0).

ECE (15 equal-width bins; lower is better), mean over seeds:

| Condition | B1 | B4 | B6 | MetaDetect + global | QARL |
|---|---|---|---|---|---|
| clean | 0.191 | 0.029 | 0.032 | 0.024 | 0.025 |
| gaussian_noise/mild | 0.175 | 0.033 | 0.052 | 0.025 | 0.031 |
| gaussian_noise/moderate | 0.152 | 0.071 | 0.096 | 0.055 | 0.052 |
| gaussian_noise/severe | 0.206 | 0.127 | 0.168 | 0.084 | 0.114 |
| motion_blur/mild | 0.200 | 0.028 | 0.021 | 0.024 | 0.022 |
| motion_blur/moderate | 0.201 | 0.031 | 0.045 | 0.037 | 0.031 |
| motion_blur/severe | 0.086 | 0.105 | 0.139 | 0.110 | 0.100 |
| low_contrast/mild | 0.201 | 0.025 | 0.037 | 0.021 | 0.024 |
| low_contrast/moderate | 0.225 | 0.037 | 0.025 | 0.028 | 0.029 |
| low_contrast/severe | 0.319 | 0.103 | 0.025 | 0.038 | 0.039 |
| low_resolution/mild | 0.202 | 0.027 | 0.028 | 0.028 | 0.024 |
| low_resolution/moderate | 0.210 | 0.026 | 0.047 | 0.038 | 0.027 |
| low_resolution/severe | 0.226 | 0.046 | 0.074 | 0.039 | 0.037 |
| impulse_noise/mild | 0.189 | 0.033 | 0.044 | 0.030 | 0.025 |
| impulse_noise/moderate | 0.185 | 0.039 | 0.058 | 0.025 | 0.024 |
| impulse_noise/severe | 0.234 | 0.031 | 0.053 | 0.022 | 0.019 |
| **equal average, mean ± sd over seeds** | 0.200 ± 0.012 | 0.049 ± 0.003 | 0.059 ± 0.007 | 0.039 ± 0.003 | 0.039 ± 0.003 |

Observations:
- The raw score is poorly calibrated as a correctness probability (ECE ≈ 0.20); all learned models are much better (0.04–0.06). B2 (temperature scaling) is the proper calibration baseline for B1 and is still to be run.
- **Global quality improves calibration:** ECE 0.049 (B4) → 0.039 (MetaDetect + global and QARL), lower in all three seeds (sd 0.003). Largest gains where image quality changes the base rate of errors: severe low contrast 0.103 → 0.039, severe Gaussian noise 0.127 → 0.084 (MetaDetect + global) / 0.114 (QARL). The local contrast adds nothing further. No interval for the ECE difference yet (descriptive).
- Severe motion blur is poorly calibrated for every learned model (≈ 0.10–0.14).
- So the quality features do not improve ranking within a condition (AUROC) but make the probabilities more trustworthy across conditions — consistent with B6: global quality tells the model *how degraded the image is*, not *which box is wrong*.

### B2, ECE intervals and three-level labels (`reliability.py`, `stats.py`, `src/thresholds.py`)
**B2 (temperature scaling)**: p = sigmoid(logit(score) / T), T fitted per seed and outer fold by condition-balanced log-loss. T = 0.42–0.47 in all folds (< 1: the raw score is *under*-confident as a correctness probability, e.g. many detections with score ≈ 0.5 are correct). AUROC 0.828 vs. B1 0.829 — identical ranking within a fold; the tiny difference comes from slightly different T across folds.

ECE differences, paired group bootstrap (2,000), equal average over 16 conditions, mean over seeds (negative = better calibrated):

| Difference | Estimate | 95 % CI |
|---|---|---|
| **QARL − B4** | **−0.0104** | **[−0.0126, −0.0039]** |
| MetaDetect + global − B4 | −0.0101 | [−0.0121, −0.0041] |
| B4 − B2 | −0.0720 | [−0.0759, −0.0585] |
| QARL − B2 | −0.0824 | [−0.0850, −0.0655] |
| B2 − B1 | −0.0787 | [−0.0846, −0.0703] |

ECE (mean over seeds): B1 0.200, **B2 0.121**, B4 0.049, B6 0.059, MetaDetect + global 0.039, QARL 0.039.
- Temperature scaling halves the raw-score ECE but one global T cannot follow the conditions: under severe Gaussian noise and severe low contrast B2 is *worse* than or as bad as B1 (0.262 vs. 0.206; 0.260 vs. 0.319). *Correction (2026-12-22): under severe low contrast B2 is better than B1 (0.260 vs. 0.319), only still poorly calibrated.* The learned models adapt per detection.
- **QARL is better calibrated than B4, with an interval excluding 0** (−0.010; ≈ 21 % lower ECE), driven by the global quality features (MetaDetect + global gives the same gain). This is the main positive result for the quality features on val (descriptive; the pre-registered primary test is AUROC).

**Three-level labels** (`src/thresholds.py`): τhigh = lowest threshold whose reliable group is ≥ 90 % correct, τlow = highest threshold whose unreliable group is ≥ 80 % incorrect, both chosen per seed and outer fold on the out-of-fold predictions of the other four folds (condition-balanced) and applied to the held-out fold. Equal average over 16 conditions, mean (sd) over seeds:

| Method | Reliable precision | Reliable coverage | Incorrect within unreliable | Share of all incorrect labelled unreliable | Uncertain share | Unreliable share |
|---|---|---|---|---|---|---|
| B1 | 0.876 (0.007) | 0.652 (0.012) | 0.571 (0.030) | 0.005 (0.005) | 0.345 (0.012) | 0.003 (0.003) |
| B4 | 0.891 (0.003) | 0.698 (0.016) | 0.707 (0.005) | 0.480 (0.020) | 0.105 (0.021) | 0.197 (0.006) |
| B6 | 0.803 (0.027) | 0.062 (0.037) | 0.580 (0.035) | 0.054 (0.038) | 0.887 (0.017) | 0.051 (0.036) |
| MetaDetect + global | 0.891 (0.001) | 0.717 (0.015) | 0.710 (0.014) | 0.500 (0.013) | 0.078 (0.016) | 0.205 (0.004) |
| QARL | 0.892 (0.002) | 0.716 (0.021) | 0.706 (0.009) | 0.506 (0.010) | 0.077 (0.021) | 0.208 (0.005) |

- **The raw score cannot form an unreliable group**: with B1 only 0.3 % of detections fall below τlow and 0.5 % of incorrect detections are caught (all detections already have score ≥ 0.25, and low scores are not mostly wrong). B4 / QARL label ≈ 20 % of detections unreliable and catch ≈ 48–51 % of all incorrect detections, and leave far fewer detections "uncertain" (8–10 % vs. 35 %).
- QARL vs. B4: slightly higher reliable coverage (0.716 vs. 0.698) and incorrect captured (0.506 vs. 0.480); no intervals yet.
- **Targets are not met out-of-sample on the per-condition average**: reliable precision 0.89 (target 0.90), incorrect within unreliable ≈ 0.71 (target 0.80). Thresholds are pooled over conditions, so the rate varies by condition: reliable precision 0.92–0.94 on clean / low contrast / low resolution, but 0.73 at severe motion blur and 0.80–0.84 at severe impulse / Gaussian noise (QARL). Reported as is; a per-condition threshold is not possible in deployment because the condition is unknown.

## 2026-12-09 (Wed) — E5 day / night (`src/daynight.py`)

**Setup (Sec. 7–8: day/night subsets evaluated separately).** No refit: the out-of-fold predictions of the main reliability models (fitted on all val images) are split by filename prefix and scored per subset. Same aggregation as the main analysis (equal average over 16 conditions, then mean over seeds). Paired group bootstrap (2,000) resamples original images *within* each subset (descriptive).

| Subset | Images | Persons | Scored detections (all conditions, seeds) |
|---|---|---|---|
| day (`0_`) | 95 | 308 | 14,042 |
| night (`1_`) | 195 | 860 | 42,077 |

Detection at the operating point (conf 0.25, IoU 0.5), mean over seeds, clean | mean of 15 corrupted:

| Subset | Precision | Recall | Missed persons per condition |
|---|---|---|---|
| day | 0.731 \| 0.599 | 0.866 \| 0.540 | 41 \| 142 |
| night | 0.866 \| 0.758 | 0.929 \| 0.703 | 61 \| 256 |

Reliability, equal average over 16 conditions, mean ± sd over seeds:

| Subset | Metric | B1 | B2 | B4 | B6 | MetaDetect + global | QARL |
|---|---|---|---|---|---|---|---|
| day | AUROC | 0.754 ± 0.008 | 0.754 ± 0.008 | 0.794 ± 0.007 | 0.517 ± 0.025 | 0.786 ± 0.018 | 0.786 ± 0.017 |
| night | AUROC | 0.842 ± 0.016 | 0.841 ± 0.016 | 0.873 ± 0.014 | 0.551 ± 0.005 | 0.873 ± 0.011 | 0.875 ± 0.011 |
| day | ECE | 0.202 ± 0.020 | 0.149 ± 0.022 | 0.086 ± 0.006 | 0.139 ± 0.019 | 0.090 ± 0.009 | 0.091 ± 0.010 |
| night | ECE | 0.210 ± 0.008 | 0.121 ± 0.018 | 0.053 ± 0.002 | 0.064 ± 0.004 | 0.043 ± 0.002 | 0.042 ± 0.002 |

Clean only (AUROC): day B1 0.849, B4 0.830, QARL 0.827; night B1 0.923, B4 0.909, QARL 0.915 — B4 / QARL below B1 on clean in both subsets, as in the pooled analysis.

Paired group bootstrap within subset, 95 % CI:

| Difference | Day | Night |
|---|---|---|
| AUROC B4 − B1 | +0.040 [+0.009, +0.070] | +0.031 [+0.020, +0.042] |
| AUROC QARL − B4 | −0.008 [−0.016, −0.0003] | +0.002 [−0.003, +0.007] |
| ECE QARL − B4 | +0.005 [−0.006, +0.016] | −0.011 [−0.013, −0.006] |

Observations:
- **Day is harder for the detector**: lower precision (0.73 vs. 0.87 clean) and a larger recall drop under corruption (0.87 → 0.54 vs. 0.93 → 0.70). Likely cause: sun-heated surfaces lower the thermal contrast between persons and background (not tested).
- **Reliability is also harder in day** for every method (AUROC ≈ 0.08 lower, ECE higher), but **B4 beats the raw score in both subsets** (intervals exclude 0).
- **The pooled QARL calibration gain comes from night**: night ECE QARL − B4 = −0.011 (interval excludes 0), day shows no gain (+0.005, interval includes 0). In day, QARL ranks slightly *worse* than B4 (−0.008; upper bound just below 0; descriptive, not corrected for multiple comparisons, 95 images).
- Possible reason (hypothesis): night has ≈ 3× more detections, so the shared model mostly learns night relationships; in day, global contrast / noise also reflect scene content (heated surfaces, shadows), not only degradation. Day-only calibration is also worse for all methods (fewer correct detections than the night-dominated fit expects).
- Day results rest on 95 images (308 persons); intervals are wide.

## 2026-12-10 (Thu) — E7 motion blur held out (`src/e7_motion_blur.py`)

**Why.** The main reliability models see all five corruptions in training. In a real mission the drone can meet a degradation that was never in the training data. E7 asks whether the reliability layer still works on an unseen degradation. Motion blur is the held-out corruption (Sec. 9), as it is the most realistic one for a moving, vibrating UAV.

**Protocol** (identical to the main models except for the training data):
- Same detector seeds and the same outer 5-fold map grouped by original image, so E7 and the main models are compared on exactly the same detections (paired).
- For outer fold k, each learned model is tuned (inner grouped 3-fold CV, same grid) and fitted only on the other four folds' detections from the **13 conditions without motion blur** (clean + 4 corruptions × 3 levels). B2's temperature is fitted on the same data (T = 0.40–0.46, as in the main fit).
- The fold-k model then predicts all of fold k's detections, including its motion-blur copies.
- τhigh / τlow for fold k are chosen on the other folds' out-of-fold predictions of the 13 seen conditions only.
- No motion-blur image influences any model, hyperparameter, temperature or threshold.
- Methods: B1, B2, B4, MetaDetect + global, QARL (B6 left out: weak on its own, AUROC 0.56).
- Evaluation on the 3 motion-blur conditions only, equal average over mild / moderate / severe, mean over seeds. "main" = the main models (motion blur seen), same detections, for reference. Paired group bootstrap (2,000 resamples of the 205 original images that have motion-blur detections), descriptive.

Motion blur, equal average over the 3 levels, mean over seeds:

| Method | Setting | AUROC | ECE | Reliable precision | Reliable coverage | Incorrect within unreliable | Share of incorrect labelled unreliable |
|---|---|---|---|---|---|---|---|
| B1 | e7 | 0.781 | 0.162 | 0.852 | 0.761 | 0.754 | 0.019 |
| B1 | main | 0.781 | 0.162 | 0.856 | 0.739 | 0.556 | 0.002 |
| B2 | e7 | 0.780 | 0.114 | 0.852 | 0.760 | 0.784 | 0.018 |
| B2 | main | 0.780 | 0.114 | 0.856 | 0.739 | 0.648 | 0.005 |
| B4 | e7 | 0.796 | 0.065 | 0.841 | 0.843 | 0.660 | 0.311 |
| B4 | main | 0.800 | 0.055 | 0.854 | 0.785 | 0.685 | 0.320 |
| MetaDetect + global | e7 | 0.797 | 0.067 | 0.842 | 0.850 | 0.651 | 0.344 |
| MetaDetect + global | main | 0.800 | 0.057 | 0.854 | 0.786 | 0.635 | 0.337 |
| QARL | e7 | 0.796 | 0.068 | 0.841 | 0.849 | 0.653 | 0.354 |
| QARL | main | 0.801 | 0.051 | 0.854 | 0.783 | 0.637 | 0.347 |

Per level, E7 (B1 / B4 / QARL):

| Level | AUROC | ECE | Reliable precision |
|---|---|---|---|
| mild | 0.887 / 0.876 / 0.878 | 0.200 / 0.029 / 0.030 | 0.932 / 0.914 / 0.916 |
| moderate | 0.791 / 0.823 / 0.821 | 0.201 / 0.029 / 0.033 | 0.895 / 0.884 / 0.886 |
| severe | 0.663 / 0.688 / 0.690 | 0.086 / 0.137 / 0.141 | 0.728 / 0.724 / 0.721 |

For comparison, main-model ECE at severe motion blur (2026-12-08): B4 0.105, QARL 0.100.

Paired group bootstrap, motion blur only, 95 % CI:

| Difference | AUROC | ECE (negative = better) |
|---|---|---|
| QARL_e7 − B4_e7 | +0.0008 [−0.0033, +0.0045] | +0.0030 [−0.0036, +0.0079] |
| B4_e7 − B4_main (cost of not seeing motion blur) | −0.0047 [−0.0103, +0.0008] | +0.0103 [+0.0022, +0.0153] |
| QARL_e7 − QARL_main | −0.0050 [−0.0120, +0.0018] | +0.0167 [+0.0049, +0.0214] |

Observations:
- **Ranking transfers to the unseen degradation.** Not seeing motion blur costs only ≈ 0.005 AUROC for B4 and QARL (intervals include 0), and the learned models stay above the raw score (0.796 vs. 0.781; descriptive, no interval). The gain over B1 is at moderate and severe blur (+0.03); at mild blur the raw score ranks best (0.887 vs. 0.876–0.878), as on clean images.
- **Calibration does not transfer as well.** ECE gets worse for both B4 (+0.010) and QARL (+0.017), intervals exclude 0. The loss sits at severe blur (B4 0.105 → 0.137, QARL 0.100 → 0.141); mild and moderate stay at ≈ 0.03.
- **QARL's calibration advantage over B4 disappears on unseen blur** (+0.003, interval includes 0; main models: QARL better than B4 overall). Hypothesis: the global quality features help calibration by mapping image quality to error rates seen in training. For a degradation never seen, the mapping from blur/noise/contrast values to error rate is not learned, so the extra features do not help. Consistent with E5, where the QARL calibration gain was also limited to night.
- **Thresholds become too permissive on unseen blur**: reliable coverage rises (0.78 → 0.84–0.85) while reliable precision drops slightly (0.854 → 0.841). The share of incorrect detections caught stays about the same (0.31–0.35). B1 / B2 still catch almost no incorrect detections (≈ 2 %); their e7 vs. main difference comes only from thresholds chosen without motion blur.
- Severe motion blur stays the hardest condition for every method (reliable precision ≈ 0.72, seen or unseen).

### D-ECE (`src/dece.py`, Sec. 8)

**Why.** ECE groups detections by predicted probability only, so a model can look well calibrated on average while being systematically over- or under-confident for, e.g., small boxes or boxes near the border. D-ECE (Küppers et al., 2020) also bins by box location and scale. Relevant here because persons in HIT-UAV are small and appear anywhere in the frame.

**Setup.** Fixed bins shared by all methods: p 5 equal-width × centre-x 3 × centre-y 3 × scale (√area) 3, scale edges = tertiles of all val detections (12.1 / 16.8 px) → 135 bins. D-ECE = Σ_b (n_b / N) |accuracy_b − mean p_b|, per seed and condition, equal average over the 16 conditions, then mean over seeds. Paired group bootstrap (2,000 resamples of the 288 original images with detections), descriptive.

| | B1 | B2 | B4 | B6 | MetaDetect + global | QARL |
|---|---|---|---|---|---|---|
| D-ECE, mean ± sd over seeds | 0.234 ± 0.012 | 0.163 ± 0.020 | 0.093 ± 0.008 | 0.138 ± 0.006 | 0.083 ± 0.004 | 0.083 ± 0.005 |
| ECE (2026-12-08), for reference | 0.200 | 0.121 | 0.049 | 0.059 | 0.039 | 0.039 |
| Share of detections in sparse bins (< 10) | 0.21 | 0.32 | 0.26 | 0.14 | 0.26 | 0.26 |

| Difference | D-ECE | 95 % CI |
|---|---|---|
| **QARL − B4** | **−0.0103** | **[−0.0121, −0.0062]** |
| MetaDetect + global − B4 | −0.0100 | [−0.0110, −0.0060] |
| B4 − B2 | −0.0696 | [−0.0742, −0.0562] |
| B2 − B1 | −0.0711 | [−0.0753, −0.0586] |

Per condition (mean over seeds), selected: severe Gaussian noise B1 0.315 / B2 0.344 / B4 0.211 / QARL 0.184; severe low contrast 0.323 / 0.269 / 0.124 / 0.073; severe motion blur 0.144 / 0.188 / 0.152 / 0.137.

Observations:
- **Same ordering as ECE**: B1 > B2 > B6 > B4 > MetaDetect + global ≈ QARL. The QARL calibration gain over B4 (−0.010) holds when location and box scale are also taken into account (interval excludes 0), so it is not an average that hides worse calibration for some box sizes or positions.
- D-ECE is ≈ 0.04 higher than ECE for the learned models. Part of this is a finite-sample effect: 21–32 % of detections fall in bins with fewer than 10 detections, where |accuracy − confidence| is noisy and biased upwards. Absolute D-ECE values should therefore not be over-interpreted; differences between methods on the same bins are the meaningful quantity (sparse-bin limitation, reported as required by Sec. 8).
- As with ECE, B2 is worse than B1 under severe Gaussian noise and severe motion blur: one global temperature cannot follow the condition.

### QARL+ — exploratory extension, definition fixed before running (branch `qarl-plus`)

**Status: exploratory, not in the proposal.** The proposal's QARL, baselines and primary test (QARL − B4 AUROC) are unchanged. QARL+ is designed after seeing the val results, so its val numbers are optimistic; it is frozen before any test-set evaluation, which is the honest check. One run with the definition below; no feature changes after seeing its results.

**Motivation (val, all conditions and seeds).** Incorrect detections by best IoU with any person box: background (< 0.1) 65 %, poorly localised (0.1–0.5) 27 %, duplicate (≥ 0.5, person already matched) 7 %. QARL labels 83 % of background and 92 % of duplicate errors unreliable, but only 44 % of poorly localised ones; **58 % of the incorrect detections QARL labels "reliable" are poorly localised.** Poor localisation dominates under motion blur (64 % of its errors) and low resolution (55 %); impulse-noise errors are mostly background (82 %). Median box size is 9.4 px for incorrect vs. 15.4 px for correct detections, so part of the poor-localisation errors reflects the strict IoU 0.5 on tiny objects (to be examined in E8, IoU 0.3). Global quality (B6, E5, E7) tells how degraded the image is, not which box is wrong.

**Features** (`src/qarl_plus_features.py`, 8 per box):
- G1 localisation agreement with the thermal blob. Window = box enlarged 2× (clipped); ring = window minus box; hot pixels > ring mean + 1.0 × ring std; blob = hot 8-connected component with most pixels inside the box. `a_iou` (blob bounding box vs. detection box), `a_offset` (blob centroid to box centre / box diagonal, capped at 2), `a_inside` (share of blob inside the box), `a_fill` (share of box covered by the blob). No hot pixel in the box → 0 / 2 / 0 / 0.
- G2 box-level quality, read inside the box from whole-image maps: `q_blur` (Laplacian variance), `q_blur_rel` (q_blur / image Laplacian variance), `q_noise` (std of image − median 3×3), `q_edge` (mean Sobel magnitude).

**Models** (`src/qarl_plus.py`), fitted exactly like the main models (same seeds, outer folds, inner tuning grid, condition-balanced weights): `qarl_g1` = QARL + G1, `qarl_g2` = QARL + G2, **`qarl_plus` = QARL + G1 + G2** (the QARL+ model; G1 / G2 models only explain where a change comes from).

**Pre-specified comparisons** (val, out-of-fold, descriptive): primary = AUROC QARL+ − QARL (equal average over 16 conditions, mean over seeds, paired group bootstrap 95 % CI). Secondary = ECE QARL+ − QARL; AUROC QARL+G1 − QARL, QARL+G2 − QARL, QARL+ − B4; with thresholds as in `thresholds.py`: share of poorly localised incorrect detections labelled unreliable, and reliable precision at severe motion blur. If kept, the 8 features are timed on the Raspberry Pi in E6.

**Results (single run, 2026-12-10; val, out-of-fold, equal average over 16 conditions, mean (sd) over seeds):**

Feature medians, incorrect vs. correct: `a_iou` 0.29 vs. 0.53, `a_offset` 0.23 vs. 0.12, `a_inside` 0.75 vs. 0.89, `a_fill` 0.22 vs. 0.49, `q_blur_rel` 11.6 vs. 7.8, `q_noise` 15.5 vs. 4.1, `q_edge` 77 vs. 106 — every feature separates the classes on its own.

| Method | AUROC | ECE | Reliable precision | Reliable coverage | Incorrect captured | Poorly localised captured |
|---|---|---|---|---|---|---|
| B4 | 0.861 (0.012) | 0.049 (0.003) | 0.891 | 0.698 | 0.480 | 0.400 |
| QARL | 0.863 (0.011) | 0.039 (0.003) | 0.892 | 0.716 | 0.506 | 0.425 |
| QARL + G1 | 0.865 (0.011) | 0.043 (0.003) | 0.893 | 0.721 | 0.513 | 0.433 |
| QARL + G2 | 0.864 (0.011) | 0.038 (0.003) | 0.892 | 0.721 | 0.510 | 0.427 |
| **QARL+** | 0.865 (0.010) | 0.040 (0.003) | 0.893 | 0.722 | 0.514 | 0.435 |

| Difference | Estimate | 95 % CI |
|---|---|---|
| **AUROC QARL+ − QARL (primary)** | **+0.0020** | **[−0.0006, +0.0046]** |
| AUROC QARL+G1 − QARL | +0.0024 | [−0.0003, +0.0054] |
| AUROC QARL+G2 − QARL | +0.0011 | [−0.0009, +0.0033] |
| AUROC QARL+ − B4 | +0.0040 | [−0.0012, +0.0091] |
| ECE QARL+ − QARL | +0.0009 | [−0.0026, +0.0034] |
| ECE QARL+ − B4 | −0.0095 | [−0.0124, −0.0038] |

Severe motion blur, reliable precision | poorly localised captured: QARL 0.732 | 0.229, QARL+ 0.737 | 0.244. Largest per-condition AUROC change: severe Gaussian noise 0.808 → 0.829 (QARL was below B4 there, 0.835).

Observations:
- **Null result for the primary comparison**: QARL+ adds +0.002 AUROC over QARL, interval includes 0; no calibration change. Poorly localised errors caught rise only from 42.5 % to 43.5 %.
- **The features are informative but redundant**: each one clearly separates correct from incorrect detections on its own, yet adds almost nothing on top of MetaDetect + global + local contrast. The information they carry (box–blob agreement, box sharpness, box noise) is already largely contained in the detector's own score and candidate-box spread and in the existing ring contrast.
- **Where the remaining errors sit:** of the poorly localised incorrect detections, 49 % have IoU 0.4–0.5 with a person, 29 % 0.3–0.4, 16 % 0.2–0.3 and 6 % 0.1–0.2. Half of them lie just below the matching threshold. Hypothesis: on ≈ 9 px boxes, IoU just below vs. above 0.5 is a 1–2 px shift that image evidence cannot resolve, so these labels are close to arbitrary and cap the achievable AUROC; this is a limit of the IoU 0.5 label on tiny objects rather than missing features. To be tested with E8 (matching IoU 0.3). For SAR, a box at IoU 0.45 on a person still leads the team to the person.
- Together with E3 (global quality → calibration only) this closes the feature-side question on val: neither image-level nor box-level quality improves ranking beyond MetaDetect.

## 2026-12-12 (Sat) — Raspberry Pi smoke test (Sec. 6.3, 6.6)

**Why.** Before the full edge measurements (E4, E6), check that (1) the detector can be exported without built-in NMS, (2) FP32 and INT8 run on the Raspberry Pi 5 with the same pipeline as on the laptop, and (3) the outputs agree.

**Pipeline.**
- `src/export_edge.py` (laptop): Ultralytics export to ONNX, opset 17, static input 1×3×640×800 (the letterboxed 640×512 image), output = all 10,500 raw candidates [1, 5, N], no NMS. INT8 by ONNX Runtime static quantisation (see Deviations); 200 calibration images from the **training** split (never val / test, Sec. 6.6). Model size FP32 12.8 MB → INT8 3.7 MB.
- `src/edge_infer.py`: the same letterbox, coordinate mapping and greedy NMS (conf 0.25, IoU 0.70, candidate groups recorded) as `src/detections.py`, re-implemented with NumPy so the Pi needs no PyTorch (only onnxruntime, numpy, opencv-python-headless).
- `src/pi_smoke.py` (Pi): 20 val images (clean, random, seed 0), 5 warm-up runs, 4 threads.

**Quantisation choice found in a cloud test** (12 calibration images, 10 images): quantising the DFL convolution too left only 40 % of INT8 kept boxes at IoU ≥ 0.9 with FP32; keeping DFL + decoding in FP32 gave 83 % (97 % at IoU ≥ 0.5). The DFL conv has fixed weights that turn the predicted box distribution into a distance, so 8-bit rounding shifts every box.

**Results** (seed 42; Pi 5, aarch64, Python 3.13.5, onnxruntime 1.32.0, OpenCV 5.1.0):
- **PyTorch vs. FP32 ONNX (laptop)**: identical kept boxes, raw score difference ≈ 1e-6 → the export and the NumPy pipeline are correct.
- **FP32, Pi vs. laptop**: 65 / 65 kept boxes paired (100 %), max score difference 0.023 (likely small pixel differences of the OpenCV resize between ARM and x86; to be checked in E6).
- **INT8, Pi vs. laptop**: only 81 % paired, max score difference 0.18. Expected: the same INT8 model uses different integer kernels on ARM and x86, so **INT8 results must be produced on the Pi itself**; the laptop INT8 run is not a valid reference.
- **INT8 vs. FP32, both on the Pi**: 65 vs. 67 kept boxes; paired 83.1 % at IoU ≥ 0.9 and 96.9 % at IoU ≥ 0.5; mean |score difference| 0.041 (max 0.131).
- **Rough timing** (median of 20 images, detector incl. letterbox; NMS 0.2 ms): FP32 ≈ 225 ms (≈ 4.4 FPS), INT8 ≈ 117 ms (≈ 8.5 FPS) → **≈ 1.9× faster**. Not the E6 measurement (no temperature / memory logging, few images).

Consequences for E4 / E6:
- INT8 detections (and their MetaDetect / QARL features) for E4 are generated on the Pi: val 290 images × 16 conditions × 3 seeds ≈ 14k images, ≈ 30 min per seed at ≈ 120 ms.
- INT8 changes scores by ≈ 0.04 on average and shifts some small boxes, so the reliability models and thresholds are refitted for INT8, as the proposal requires (Sec. 6.6).

### E4 — INT8 detections generated on the Pi (`src/pi_detect.py`)

**Why on the Pi.** The smoke test showed that the same INT8 model gives different outputs on ARM and x86, so INT8 detections for E4 are produced on the Pi itself. Only detector + greedy NMS run there; matching, features and reliability fitting are done on the laptop with the FP32 code.

**Run.** INT8 models for seeds 42 / 123 / 2026 (`export_edge.py --seeds 42 123 2026`, 200 training calibration images each). Val images packed with `src/pack_val_images.py` (4,640 images, 0.71 GB) and copied over the local network. On the Pi: 290 images × 16 conditions × 3 seeds = 13,920 images in **29 min** (≈ 36 s per condition, ≈ 125 ms per image incl. PNG reading), 4 threads, run in the background (`nohup`). Output: 48 files `raw_val_<condition>_s<seed>.csv` (same columns as the FP32 tables, without label), copied to `runs/int8/pi_out/`. Checked: all 48 files, no missing values.

**First observations (before labelling):**
- INT8 keeps 57,761 detections vs. 56,226 for FP32 (+2.7 %); largest increase under moderate Gaussian noise (+10–22 %).
- **INT8 scores are discretised**: within one condition ≈ 1,300 detections share only ≈ 26 distinct score values (FP32: ≈ 98 % distinct). Cause: the output of the last class convolution is also quantised to 8 bits, so the logit takes one of 256 levels, of which ≈ 26 lie above the 0.25 threshold. Expected consequence: many ties for the raw score (B1); the learned models use many features and should be less affected.
- **Decision (2026-12-12): keep this INT8 scheme.** It was fixed before running (all learned convolutions INT8) and represents a full-INT8 detector; changing it after seeing a property of its output would be a post-hoc choice. Reported as a limitation: keeping the class convolutions in FP32 would give continuous scores (not tested).

### E4 — INT8 reliability chain and comparison with FP32 (`src/label_edge.py`, `--precision int8`, `src/e4_compare.py`)

**Why.** Sec. 6.6 asks whether the reliability layer still works when the detector runs quantised on the edge device. INT8 changes scores (≈ 0.04 on average), shifts some small boxes and discretises the score, so the INT8 detections are labelled and the whole chain (features, quality, reliability fitting with the same grouped nested CV, statistics, thresholds, D-ECE) is refitted on them, as Sec. 6.6 requires. Outputs go to `runs/int8/`; FP32 results are untouched.

**Labelling** (`src/label_edge.py`): the Pi CSVs are matched with the same `match.py` (IoU ≥ 0.5, DontCare rule). Check: re-labelling FP32 tables with this script gives identical labels. 57,651 INT8 detections (correct 37,659, incorrect 19,992).

Detection at the operating point (conf 0.25, IoU 0.5), mean over seeds:

| | Precision FP32 → INT8 | Recall FP32 → INT8 |
|---|---|---|
| Clean | 0.828 → 0.810 | 0.913 → 0.914 |
| 15 corrupted (mean) | 0.727 → 0.707 | 0.660 → 0.656 |

INT8 keeps recall and loses ≈ 2 points of precision (more false positives: clean 221 → 250 incorrect per seed). The largest change is under moderate / severe Gaussian noise (precision 0.640 → 0.578, 0.633 → 0.538). Seed 2026 is much weaker under severe Gaussian noise (39 INT8 detections vs. 216 / 380 for the other seeds).

**Reliability on INT8** (val, out-of-fold, equal average over 16 conditions, mean over seeds):

| | B1 | B2 | B4 | B6 | MetaDetect + global | QARL |
|---|---|---|---|---|---|---|
| AUROC INT8 | 0.824 | 0.824 | 0.864 | 0.579 | 0.866 | 0.867 |
| AUROC FP32 (for reference) | 0.829 | 0.828 | 0.861 | 0.563 | 0.862 | 0.863 |
| ECE INT8 | 0.196 | 0.117 | 0.048 | 0.061 | 0.039 | 0.038 |
| D-ECE INT8 | 0.230 | 0.162 | 0.089 | 0.139 | 0.082 | 0.082 |

INT8 differences (paired group bootstrap, 2,000 resamples of 289 images): QARL − B4 AUROC +0.0039 [+0.0012, +0.0069], permutation p = 0.021; B4 − B1 +0.039 [+0.030, +0.048]; ECE QARL − B4 −0.0095 [−0.0107, −0.0050]; D-ECE QARL − B4 −0.0064 [−0.0080, −0.0034].

Thresholds (INT8, equal average, mean over seeds): reliable precision / coverage / incorrect captured — B1 0.862 / 0.651 / 0.160, B4 0.892 / 0.681 / 0.540, QARL 0.894 / 0.695 / 0.548 (FP32: B1 0.876 / 0.652 / 0.005, B4 0.891 / 0.698 / 0.480, QARL 0.892 / 0.716 / 0.506).

**FP32 vs. INT8** (`src/e4_compare.py`; one image weight vector is applied to both precisions in each of 2,000 bootstrap resamples, so the image pairing is kept; descriptive):

| Quantity (AUROC) | FP32 | INT8 | INT8 − FP32 | 95 % CI |
|---|---|---|---|---|
| B1 | 0.8288 | 0.8243 | −0.0045 | [−0.0107, +0.0018] |
| B4 | 0.8609 | 0.8635 | +0.0026 | [−0.0039, +0.0086] |
| QARL | 0.8630 | 0.8674 | +0.0045 | [−0.0017, +0.0103] |
| **gap B4 − B1** | +0.0321 | +0.0392 | **+0.0071** | **[+0.0018, +0.0125]** |
| **gap QARL − B1** | +0.0341 | +0.0431 | **+0.0090** | **[+0.0031, +0.0145]** |
| gap QARL − B4 | +0.0020 | +0.0039 | +0.0019 | [−0.0016, +0.0056] |

ECE: no method changes detectably (all intervals include 0 except B2, −0.005); no gap change.

Score discretisation (per seed and condition, mean): B1 1,144 distinct values in FP32 vs. **25 in INT8; 99.7 % of INT8 detections share their score with another detection** (FP32 3 %). QARL: 1,184 distinct values in INT8, 1.6 % tied.

AUROC change INT8 − FP32 per condition (mean over seeds), B1 / B4 / QARL: clean −0.023 / −0.009 / −0.011; mild conditions −0.015 to −0.021 for B1 and −0.013 to +0.002 for the learned models; severe Gaussian noise +0.047 / +0.033 / +0.065; severe motion blur +0.016 / +0.025 / +0.024.

Observations:
- **INT8 does not measurably degrade any reliability method** (AUROC and ECE intervals of INT8 − FP32 include 0), while the detector runs ≈ 1.9× faster on the Pi (smoke test).
- **The advantage of the learned layers over the raw score grows on INT8** (QARL − B1 +0.034 → +0.043, change +0.009, interval excludes 0; B4 − B1 the same). Mechanism: the INT8 raw score collapses to ≈ 25 values, so B1 cannot order the many tied detections; the learned models break the ties with box geometry, candidate-group and quality features (≈ 1,180 distinct values). Same effect in the thresholds: with ties at the lowest levels B1 now places some detections below τlow (incorrect captured 0.005 → 0.160), but still far below B4 / QARL (≈ 0.54).
- **No QARL-specific benefit**: the QARL − B4 gap does not change detectably (+0.002, interval includes 0). The INT8 QARL − B4 interval excluding 0 (p = 0.021) is therefore not a different finding from FP32 (+0.002, p = 0.41); the two are statistically indistinguishable. Val only and not the pre-registered primary test (FP32, test split).
- QARL's calibration advantage over B4 is kept on INT8 (ECE and D-ECE intervals exclude 0).
- **Limitation — different detection sets**: FP32 and INT8 are compared on the same images, not the same boxes. The per-condition pattern (small losses on clean / mild, gains on severe conditions for every method) most likely reflects that INT8 keeps different, partly easier-to-separate detections under severe degradation (e.g. many more false positives under impulse noise, few detections under severe Gaussian noise), not a real improvement in ranking. Hence only the summary metrics are compared.

## 2026-12-14 (Mon) — E6 edge efficiency on the Raspberry Pi 5 (`src/pi_bench.py`, Sec. 8 item 4)

**Why.** Sec. 8 asks for FPS, end-to-end latency, detector / NMS / feature / classifier times, peak memory and model sizes at batch size one after warm-up, with feature extraction counted as reliability overhead. The question for SAR: how much does the reliability layer cost on the edge device, compared with the detector itself?

**Setup.**
- Features re-implemented without pandas (`src/edge_features.py`) so the Pi needs only numpy, opencv, onnxruntime and scikit-learn. Checked against the laptop feature tables on 7,083 FP32 and 7,308 INT8 detections (four tables): max relative difference ≈ 1e-15, i.e. identical; grayscale from the colour image gives the same quality features as reading the file in grayscale.
- Deployable classifiers (see Deviations): `src/fit_deploy.py` on the laptop → tuned settings + training matrix; fitted on the Pi in ≈ 1–2 s (not timed).
- Pi 5, Raspberry Pi OS (Debian, kernel 6.12.75, aarch64), Python 3.13.5, onnxruntime 1.32.0, scikit-learn 1.10.0, OpenCV 5.1.0, NumPy 2.5.5; ONNX Runtime 4 threads, classifier 1 thread; active cooling. Stages timed per image: read (PNG/JPEG decode), pre (letterbox + tensor), infer, post (decode + undo letterbox), NMS, MetaDetect features, quality features, B4 / QARL predict. Pipelines: detector = read … NMS; B4 = detector + MetaDetect + predict; QARL = detector + MetaDetect + quality + predict.
- Runs: INT8 first (CPU 40 → 57 °C), FP32 directly afterwards without a cool-down (54 → 68 °C). CPU frequency stayed at 2,400 MHz and `vcgencmd get_throttled` = 0x0 throughout both runs, so no thermal throttling.

**Results** (1,600 images per precision; ms; mean / median / p95):

| Stage | FP32 | INT8 |
|---|---|---|
| read | 3.8 / 3.8 / 4.1 | 7.7 / 5.5 / 7.4 |
| pre | 6.5 / 6.4 / 7.3 | 3.8 / 3.9 / 4.1 |
| **infer** | **225.4 / 224.3 / 231.6** | **115.3 / 114.0 / 121.8** |
| post | 0.6 / 0.6 / 0.6 | 0.6 / 0.6 / 0.7 |
| NMS | 0.3 / 0.2 / 0.8 | 0.3 / 0.2 / 0.9 |
| MetaDetect features | 0.4 / 0.2 / 1.5 | 0.4 / 0.2 / 1.5 |
| quality features (QARL) | 9.9 / 9.8 / 11.1 | 8.4 / 8.1 / 9.5 |
| B4 predict | 10.1 / 4.8 / 39.6 | 10.4 / 4.8 / 40.8 |
| QARL predict | 7.2 / 4.6 / 32.7 | 6.9 / 4.7 / 26.2 |

| Pipeline | FP32: mean (median) ms, FPS | INT8: mean (median) ms, FPS |
|---|---|---|
| Detector only | 236.5 (235.5), 4.23 FPS | 127.5 (124.5), 7.84 FPS |
| + B4 | 247.0 (240.6), 4.05 FPS | 138.4 (131.0), 7.22 FPS |
| **+ QARL** | **254.0 (250.7), 3.94 FPS** | **143.3 (139.2), 6.98 FPS** |
| QARL overhead vs. detector | +17.5 ms mean (+7.4 %), median +14.8 | +15.7 ms mean (+12.3 %), median +13.6 |

| | FP32 | INT8 |
|---|---|---|
| Peak memory (process RSS) | 270 MB (206 MB after loading models) | 235 MB (199 MB after loading) |
| Detector ONNX | 12.2 MB | 3.5 MB |
| B4 / QARL classifier (pickled) | 0.29 / 0.30 MB | 0.28 / 0.72 MB |

Per condition, the QARL overhead grows with the number of kept boxes: median 8–9 ms under severe Gaussian noise (median 0 detections), 14–15 ms on clean images, 20 ms under severe impulse noise. Day vs. night: same detector time; QARL pipeline 2–3 ms slower at night (≈ 1 more detection per image).

Observations:
- **INT8 is ≈ 1.8× faster end to end** (QARL pipeline 254 → 143 ms; inference alone 225 → 115 ms, 2.0×), with 4× smaller detector weights and ≈ 35 MB less peak memory. Together with E4 (no measurable loss in reliability), INT8 is the better deployment choice.
- **The reliability layer is cheap**: ≈ 15–18 ms per image regardless of precision (the features and the classifier are the same code); its share is larger for INT8 (12 % vs. 7 %) only because the detector is faster. MetaDetect features cost < 0.5 ms; most of the overhead is the classifier call (median ≈ 4.7 ms, mostly a fixed per-call cost) and, for QARL only, the image-quality features (8–10 ms, Laplacian / median filter / std on the full 640 × 512 image).
- **QARL vs. B4 cost**: QARL adds ≈ 5–8 ms over B4 (quality features). For a ≈ 1 % AUROC difference that is not significant on val and a significant calibration gain, this is the price of the quality features on the edge.
- **Memory is not a constraint**: < 300 MB peak, well within the 2 GB Pi 5 of the proposal.
- **Classifier latency spikes**: predict p95 (26–41 ms) is far above its median (≈ 4.7 ms) in both precisions, most likely contention with ONNX Runtime threads still spinning after inference. Medians are reported as the main latency figure; the means and FPS include the spikes. Not investigated further (an ONNX Runtime setting without spinning would be the next check).
- Smaller differences between runs (read 3.8 vs. 5.5 ms median, pre 6.4 vs. 3.9 ms) concern the same code in both precisions and are within run-to-run noise of file I/O and caching; they do not change the conclusions.

## 2026-12-14 (Mon) — E8 sensitivity analysis, part 1: 95 % target and matching IoU 0.3 (Sec. 9)

**Why.** Sec. 9: E8 varies confidence (0.01), matching IoU (0.3) and the reliable-group target (95 %), one factor at a time with all other settings at their main values, rebuilding labels and refitting the reliability models consistently. Question: do the conclusions depend on these choices? FP32, val. Outputs in separate folders; the main results are untouched (`match.py` refuses non-default settings without `--run`).

**Code.** `paths.py` run variants `e8_iou03`, `e8_conf001`; `--run` option (alias of `--precision`) in the chain; `thresholds.py --target-high` (outputs `*_t95.csv`); `match.py --conf / --match-iou / --run`; `label_edge.py --from-tables fp32 --match-iou 0.3 --run e8_iou03` relabels the existing FP32 detections (same boxes and candidate groups, so only the labels change).

### E8a — reliable target 95 % (main models, only τhigh changes)

Equal average over 16 conditions, mean (sd) over seeds:

| Method | Reliable precision | Reliable coverage (90 % → 95 %) | Incorrect within unreliable | Incorrect captured | Uncertain share (90 % → 95 %) |
|---|---|---|---|---|---|
| B1 | 0.936 (0.008) | 0.652 → 0.464 | 0.571 | 0.005 | 0.345 → 0.533 |
| B4 | 0.941 (0.006) | 0.698 → 0.491 | 0.707 | 0.480 | 0.105 → 0.311 |
| B6 | 0.759 (0.145) | 0.062 → 0.009 | 0.581 | 0.054 | 0.887 → 0.941 |
| MetaDetect + global | 0.941 (0.003) | 0.717 → 0.504 | 0.710 | 0.500 | 0.078 → 0.291 |
| QARL | 0.940 (0.006) | 0.716 → 0.513 | 0.706 | 0.506 | 0.077 → 0.280 |

- The stricter target shrinks the reliable group by ≈ 30 % (QARL coverage 0.72 → 0.51) and moves those detections to "uncertain" (QARL 8 % → 28 %); the unreliable side is unchanged (τlow does not depend on the high target).
- As with 90 %, the target is slightly missed out of sample on the per-condition average (0.94 vs. 0.95).
- Ordering unchanged: QARL ≈ MetaDetect + global ≥ B4 > B1 in coverage.

### E8b — matching IoU 0.3 (same FP32 detections, relabelled; chain refitted)

Detection (mean over seeds): clean precision 0.828 → 0.855, recall 0.913 → 0.942; 15 corrupted precision 0.727 → 0.787, recall 0.660 → 0.708. 2,625 of 56,119 detections (4.7 %) change from incorrect to correct (correct 37,881 → 40,506). The largest precision gains are where poorly localised errors dominated: severe motion blur 0.656 → 0.874, severe low resolution 0.823 → 0.928.

Reliability (val, out-of-fold, equal average over 16 conditions, mean ± sd over seeds):

| | B1 | B2 | B4 | B6 | MetaDetect + global | QARL |
|---|---|---|---|---|---|---|
| AUROC IoU 0.3 | 0.867 ± 0.011 | 0.867 | 0.899 ± 0.008 | 0.574 | 0.900 ± 0.006 | **0.902 ± 0.006** |
| AUROC IoU 0.5 (main) | 0.829 | 0.828 | 0.861 | 0.563 | 0.862 | 0.863 |
| ECE IoU 0.3 | 0.248 | 0.153 | 0.047 | 0.042 | 0.033 | **0.032** |
| D-ECE IoU 0.3 | 0.274 | 0.185 | 0.079 | 0.110 | 0.069 | **0.068** |

| Difference (paired group bootstrap, 2,000 resamples of 288 images) | IoU 0.3 | 95 % CI | IoU 0.5 (main) |
|---|---|---|---|
| **AUROC QARL − B4** | **+0.0039** | **[−0.0004, +0.0081]**, permutation **p = 0.129** | +0.0020, p = 0.41 |
| AUROC B4 − B1 | +0.0312 | [+0.0229, +0.0395] | +0.0321 |
| AUROC QARL − B1 | +0.0351 | [+0.0271, +0.0430] | +0.0341 |
| AUROC MetaDetect + global − B4 | +0.0011 | [−0.0026, +0.0048] | +0.0012 |
| **ECE QARL − B4** | **−0.0145** | **[−0.0164, −0.0091]** | −0.0104 |
| ECE MetaDetect + global − B4 | −0.0130 | [−0.0151, −0.0079] | −0.0101 |
| **D-ECE QARL − B4** | **−0.0109** | **[−0.0128, −0.0069]** | −0.0103 |

AUROC per condition, IoU 0.5 → 0.3 (B4 / QARL): severe motion blur 0.692 / 0.695 → 0.831 / 0.832; severe low contrast 0.802 / 0.809 → 0.904 / 0.916; severe low resolution 0.792 / 0.803 → 0.882 / 0.888; clean 0.891 / 0.896 → 0.909 / 0.913; severe Gaussian noise 0.835 / 0.808 → 0.823 / 0.840 (QARL now above B4). ECE at severe motion blur: B4 0.105 → 0.034, QARL 0.100 → 0.032 (now at the level of the other conditions).

Thresholds (equal average, mean over seeds): QARL reliable precision 0.890, coverage 0.864, incorrect within unreliable 0.795, incorrect captured 0.411, **uncertain share 0.000** (B4: 0.886 / 0.857 / 0.763 / 0.434 / 0.000; B1: 0.876 / 0.791 / 0.600 / 0.008 / 0.205).

Observations:
- **The primary conclusion does not depend on the matching IoU**: QARL − B4 AUROC grows slightly (+0.002 → +0.004) but stays non-significant (p = 0.13). The learned models beat the raw score by the same margin (≈ +0.03).
- **The calibration gain of the quality features is robust and larger at IoU 0.3** (ECE QARL − B4 −0.0145, D-ECE −0.0109, intervals exclude 0). It again comes from the global quality features (MetaDetect + global −0.0130).
- **The strict IoU 0.5 caps the achievable AUROC on tiny objects** (hypothesis from the QARL+ error analysis, now supported): with IoU 0.3 all methods gain ≈ 0.04 AUROC, and the gains concentrate in the conditions dominated by poorly localised errors (severe motion blur +0.14, severe low contrast / low resolution +0.09–0.11). The poor calibration and ranking at severe motion blur under IoU 0.5 were largely a labelling effect: the detector finds the person but shifts the box by 1–2 px on ≈ 9 px objects. For SAR, such detections lead the team to the person.
- **Severe Gaussian noise remains the hardest condition** for ranking and calibration; there QARL is clearly better than B4 at IoU 0.3 (AUROC 0.840 vs. 0.823, ECE 0.094 vs. 0.177).
- **Three-level output collapses to two levels for the learned models**: with better separation, the prespecified "largest reliable group ≥ 90 % correct" and "largest unreliable group ≥ 80 % incorrect" overlap, so τlow is capped at τhigh (rule fixed in `thresholds.py` from the start) and no detection is left uncertain. The unreliable target is now met (0.795), but the explicit human-review band disappears and 20 % of "unreliable" detections are still correct persons. Not changed post hoc; a deployment wanting a review band would use stricter targets (E8a: 95 % gives 28 % uncertain at IoU 0.5).

## 2026-12-15 (Tue) — E8 sensitivity analysis, part 2: confidence 0.01 (Sec. 9)

**Run.** `match.py --all --conf 0.01 --run e8_conf001`: new FP32 detections with confidence 0.01 (same NMS IoU 0.70, matching IoU 0.5); the MetaDetect candidate pool is all raw boxes ≥ 0.01. Then the full chain with `--run e8_conf001`. Detection ≈ 10 min (GPU), features + quality ≈ 6 min, reliability ≈ 4 h (5 methods; interrupted once by the laptop sleeping and resumed from the saved per-method files), stats ≈ 15 min.

**Detection** (mean over seeds): 310,103 scored detections (main 56,119; ×5.5), of which only 14 % are correct (43,990 vs. 37,881 in the main setting). 197k (63 %) come from impulse noise (severe: up to 53,552 per seed, precision 1.5 %). Clean precision 0.828 → 0.455, recall 0.913 → 0.951; 15 corrupted precision 0.727 → 0.352, recall 0.660 → 0.774. Missed persons 18,183 → 12,074 (−34 %). Quality features of the added (incorrect) detections: l_absdiff 6.8 vs. 23.2 for correct ones — mostly low-score boxes with no warm object.

**Reliability** (val, out-of-fold, equal average over 16 conditions, mean over seeds):

| | B1 | B2 | B4 | B6 | MetaDetect + global | QARL |
|---|---|---|---|---|---|---|
| AUROC conf 0.01 | 0.921 | 0.920 | 0.952 | 0.608 | 0.953 | **0.954** |
| AUROC conf 0.25 (main) | 0.829 | 0.828 | 0.861 | 0.563 | 0.862 | 0.863 |
| ECE conf 0.01 | 0.109 | 0.107 | 0.033 | 0.041 | 0.022 | **0.022** |
| D-ECE conf 0.01 | 0.118 | 0.116 | 0.043 | 0.096 | 0.034 | **0.034** |

| Difference (paired group bootstrap, 2,000 resamples of 290 images) | conf 0.01 | 95 % CI | conf 0.25 (main) |
|---|---|---|---|
| **AUROC QARL − B4** | **+0.0022** | **[+0.0013, +0.0032]**, permutation **p = 0.0003** | +0.0020, p = 0.41 |
| AUROC B4 − B1 | +0.0314 | [+0.0283, +0.0351] | +0.0321 |
| AUROC QARL − B1 | +0.0336 | [+0.0305, +0.0372] | +0.0341 |
| AUROC MetaDetect + global − B4 | +0.0008 | [+0.0001, +0.0014] | +0.0012 |
| **ECE QARL − B4** | **−0.0105** | **[−0.0108, −0.0071]** | −0.0104 |
| ECE MetaDetect + global − B4 | −0.0110 | [−0.0111, −0.0075] | −0.0101 |
| ECE B2 − B1 | −0.0017 | [−0.0023, −0.0011] | −0.0787 |
| **D-ECE QARL − B4** | **−0.0088** | **[−0.0086, −0.0058]** | −0.0103 |
| D-ECE MetaDetect + global − B4 | −0.0087 | [−0.0083, −0.0057] | −0.0100 |

Sparse D-ECE bins (< 10 detections): 3–4 % of detections (main 21–32 %). For the calibration differences the point estimate lies at or just outside the percentile interval: ECE / D-ECE are biased statistics, so the bootstrap distribution of the difference is shifted towards 0; the sign is unaffected.

Thresholds (equal average, mean over seeds):

| Method | Reliable precision | Reliable coverage | Incorrect within unreliable | Incorrect captured | Uncertain share | Unreliable share |
|---|---|---|---|---|---|---|
| B1 | 0.854 | 0.308 | 0.870 | 0.942 | 0.000 | 0.692 |
| B4 | 0.878 | 0.319 | 0.880 | 0.940 | 0.000 | 0.681 |
| B6 | 0.702 | 0.001 | 0.706 | 0.579 | 0.462 | 0.537 |
| MetaDetect + global | 0.878 | 0.326 | 0.889 | 0.938 | 0.000 | 0.674 |
| QARL | 0.880 | 0.326 | 0.889 | 0.938 | 0.000 | 0.674 |

Observations:
- **Same effect size, now detectable.** QARL − B4 AUROC is +0.0022 (main +0.0020), but with 5.5× more detections the interval narrows from ≈ ±0.004 to ≈ ±0.001 and the difference becomes significant (p = 0.0003). The added detections are the kind where the local ring contrast is informative (no warm object). This is a sensitivity run, not the pre-registered primary test (confidence 0.25, test split), whose val result stays non-significant; it suggests that the main-setting null result partly reflects limited power for a difference of ≈ 0.002 AUROC, which also applies to the test split.
- **All AUROCs rise by ≈ 0.09** because most added detections are very-low-score noise that is easy to separate; absolute values are not comparable with the main setting, differences between methods are.
- **Calibration gain of the quality features holds again** (ECE −0.0105, D-ECE −0.0088), now in all three E8 settings and in INT8.
- **The raw score forms a useful unreliable group at confidence 0.01**: low-score detections are almost all wrong, so B1 now captures 94 % of the incorrect detections (main: 0.5 %), like the learned models. The learned layer keeps its AUROC (+0.03) and calibration advantage over B1, but its threshold-level advantage largely disappears in this setting. B2 barely changes B1 (ECE −0.002): at confidence 0.01 the raw score is already much better calibrated.
- **Uncertain band collapses again** (prespecified τlow cap, as in E8b).
- **SAR trade-off**: a low confidence threshold with a reliability layer on top finds 34 % more of the missed persons (recall corrupted 0.66 → 0.77) while the layer labels ≈ 94 % of the added false positives unreliable; the cost is a lower reliable-group precision (0.88 vs. 0.89 target 0.90) and ≈ 5× more boxes to process on the edge (feature + classifier cost scales with the number of boxes, E6).

## 2026-12-17 (Thu) — Frozen protocol for the final test run (written and committed before any test-split detection)

**Why.** Sec. 6.4–6.5, 9: the test split is used only for the final evaluation, once; nothing is tuned or changed after seeing test results. Everything below is fixed now, before the first test-split detection is produced (no `runs/tables/det_test_*` exists at the time of writing). If a bug is found after the test run, the fix is documented and both results are reported.

**Data and detections.** Official test split, 579 images; clean + the 15 Table 1 conditions (generated by `src/corrupt.py` together with val on 2026-12-03, settings frozen after the training-only pilot; never inspected or used since). Detector checkpoints of seeds 42 / 123 / 2026 unchanged; input 800, external greedy NMS IoU 0.70, **confidence 0.25**, one-to-one matching at **IoU 0.5**, DontCare rule (IoA ≥ 0.5 → ignored). `py src/match.py --split test --all`.

**Features.** Unchanged code: 46 MetaDetect features (`features.py`), global quality g_blur / g_noise / g_contrast and local ring contrast l_diff / l_absdiff (`quality.py`).

**Final reliability models** (`src/final_test.py`, proposal: "refitted on validation data after selection, without using test images"). For each method (B2, B4, B6, MetaDetect + global, QARL) and each detector seed separately, on all val detections of that seed (16 conditions): hyperparameters chosen by the same grouped inner 3-fold CV and grid as `reliability.py` (max_depth 2/3/4, learning_rate 0.02/0.05/0.1, min_samples_leaf 20/50, 400 iterations, selection by the equal average of per-condition AUROC, inner fold map seed 1), condition-balanced weights, then one model fitted on all val detections; B2 = one temperature fitted on all val detections (condition-balanced log-loss). B1 = raw score. Each model scores the test detections of its own seed.

**Thresholds.** Per method and seed, chosen on the val out-of-fold predictions (`runs/reliability/oof_val.csv`, all five folds pooled), condition-balanced, with the main rules: τhigh = largest reliable group with ≥ 90 % correct, τlow = largest unreliable group with ≥ 80 % incorrect, τlow capped at τhigh. **Minimum-support rule (fixed now):** a label is active only if its val group contains at least **100 detections** (unweighted count, per method and seed); otherwise it is disabled (no reliable label: τhigh = +∞; no unreliable label: τlow = −∞) and reported as disabled. Resulting val group sizes (pooled val thresholds, checked on val only with `src/final_test.py --split val`): the B1 unreliable group has 7 / 31 / 130 detections for seeds 42 / 123 / 2026, so it is disabled for seeds 42 and 123 and active for seed 2026. B6 (quality only): reliable group 242 / 696 / 16 (disabled for seed 2026), unreliable group 4,503 / 0 / 2,063 (none for seed 123). All B4, MetaDetect + global and QARL groups have ≥ 4,000 detections. At the 95 % target the B6 reliable group is disabled for all seeds (19 / 6 / 16); the other methods are unchanged by the rule. Applied unchanged to the test predictions; the 95 % reliable target (secondary) uses the same rule.

**Primary test.** QARL − B4 AUROC, FP32, confidence 0.25, matching IoU 0.5, equal average over clean + 15 conditions, then mean over seeds; paired group bootstrap (2,000 resamples of original test images, seed 0) percentile 95 % interval; two-sided paired group permutation test (10,000 exchanges), α = 0.05. Effect size, interval and p-value reported together. All other comparisons descriptive.

**Also reported on test (same run, FP32):** E1 detection P / R clean vs. degraded; E2 all baselines B1, B2, B4, B6 vs. QARL (B3 if available); E3 MetaDetect → + global → QARL; ECE (15 bins) and D-ECE (135 bins, **scale edges fixed from val: 12.1 / 16.8 px**); three-level label metrics and counts; E5 day / night.

**Scope.** E4 (INT8) on test only if time allows (Pi detections on test, INT8 models fitted on INT8 val). E7, E8 and QARL+ stay validation-only and are reported as such.

## 2026-12-17 (Thu) — Final test run (FP32, frozen protocol; `src/final_test.py`)

Run once on the official test split under the protocol above (committed as c936d7a before the first test-split detection). Commands: `match.py --split test --all`, `features.py`, `quality.py`, `final_test.py` (+ `--target-high 0.95`), `stats.py`, `dece.py`, `daynight.py`, all with `--split test`. Nothing was changed after seeing test results.

**Data.** 579 images × 16 conditions × 3 seeds → 125,392 scored detections (86,716 correct, 38,676 incorrect; 69 %), 2.2× the val count. 573 original images have at least one detection and form the bootstrap / permutation groups.

**E1 detection (conf 0.25, IoU 0.5), mean over seeds.** Clean P 0.836 / R 0.924; mean of the 15 corrupted conditions P 0.739 / R 0.676. Same pattern as val: recall collapses under moderate / severe Gaussian noise (severe: R 0.02–0.16; seed 2026 keeps only 72 detections, so its per-condition metrics are noisy), impulse noise severe floods false positives (seed 42: 7,566 of 8,754 detections incorrect), severe motion blur P ≈ 0.68 / R ≈ 0.41.

**E2 / E3 (equal average over 16 conditions, mean over seeds).**

| | B1 | B2 | B4 | B6 | MetaDetect + global | QARL |
|---|---|---|---|---|---|---|
| AUROC | 0.835 | 0.835 | 0.874 | 0.584 | 0.878 | **0.880** |
| ECE (15 bins) | 0.205 | 0.121 | 0.048 | 0.047 | 0.036 | **0.034** |
| D-ECE (135 bins) | 0.226 | 0.149 | 0.076 | 0.111 | 0.066 | **0.064** |

*Correction (2026-12-22): B4 AUROC is 0.874 (0.87448), not 0.875; it had been rounded twice. The differences below were computed from unrounded values and do not change.*

Paired group bootstrap (2,000 resamples of 573 original images), 95 % percentile CI:

| Difference | Estimate | 95 % CI |
|---|---|---|
| **AUROC QARL − B4 (primary)** | **+0.0051** | **[+0.0028, +0.0073]**, permutation **p = 0.0036** (10,000) |
| AUROC MetaDetect + global − B4 | +0.0034 | [+0.0017, +0.0053] |
| AUROC B4 − B1 | +0.0397 | [+0.0332, +0.0458] |
| AUROC QARL − B1 | +0.0447 | [+0.0381, +0.0512] |
| ECE QARL − B4 | −0.0144 | [−0.0155, −0.0100] |
| ECE MetaDetect + global − B4 | −0.0120 | [−0.0127, −0.0079] |
| ECE B4 − B2 | −0.0730 | [−0.0754, −0.0643] |
| ECE B2 − B1 | −0.0838 | [−0.0886, −0.0784] |
| D-ECE QARL − B4 | −0.0114 | [−0.0122, −0.0081] |
| D-ECE MetaDetect + global − B4 | −0.0095 | [−0.0099, −0.0064] |

D-ECE uses the val scale edges 12.1 / 16.8 px; share of detections in sparse bins (< 10) 0.14 for B4 / QARL.

**Three-level labels** (val thresholds, minimum support 100; mean over 16 conditions, then seeds):

| Target 90 % | rel. precision | rel. coverage | unrel. incorrect | incorrect captured | uncertain share |
|---|---|---|---|---|---|
| B1 | 0.891 | 0.659 | 0.668 (seed 2026 only) | 0.005 | 0.339 |
| B4 | 0.906 | 0.707 | 0.748 | 0.496 | 0.105 |
| B6 | – (disabled / empty) | 0.000 | 0.636 | 0.054 | 0.951 |
| MetaDetect + global | 0.907 | 0.724 | 0.757 | 0.513 | 0.082 |
| QARL | **0.909** | **0.725** | 0.750 | **0.528** | 0.076 |

95 % target: reliable precision B1 0.943, B4 0.950, MetaDetect + global 0.954, QARL 0.953; coverage 0.471 / 0.495 / 0.508 / **0.525**; uncertain share B4 0.317, QARL 0.277. Label counts (90 %, all seeds and conditions, n = 125,392): QARL 84,241 reliable / 8,486 uncertain / 32,665 unreliable; B4 83,871 / 10,971 / 30,550; B1 80,109 / 45,007 / 276.

**E5 day / night** (models not refitted; 183 day / 396 night images). Detection clean P / R day 0.728 / 0.862, night 0.868 / 0.940. AUROC QARL − B4: day +0.0022 [−0.0041, +0.0083], night +0.0039 [+0.0018, +0.0062]. ECE QARL − B4: day −0.0111 [−0.0165, −0.0022], night −0.0146 [−0.0157, −0.0100]. B4 − B1 AUROC ≈ +0.04 in both.

**Threshold group sizes: protocol text vs. this run.** The val group sizes written into the protocol came from a code check of `final_test.py --split val` in a separate Linux environment. On the laptop run the τ values of B4, MetaDetect + global and QARL are identical, but B1 and B6 differ slightly: B1 unreliable 7 / 34 / 130 (protocol text: 7 / 31 / 130; same decision, disabled for seeds 42 and 123); B6 reliable 242 / 696 / 21 (16; still disabled for seed 2026), B6 unreliable 4,508 / 186 / 2,023 (4,503 / 0 / 2,063; seed 123 is now active). Cause (checked on val only): `thresholds.choose` sorts with an unstable sort, so the order of tied predictions, and with it the chosen cut inside a tie, depends on platform. B1 (scores rounded to 5 decimals) and especially B6 (image-level features → many identical predictions) have many ties; the continuous learned methods do not. The code was not changed after seeing test results; the laptop run is the reported result.

**Findings.**
- **Primary hypothesis supported on test.** QARL − B4 AUROC +0.0051 [+0.0028, +0.0073], p = 0.0036. On val the same comparison was +0.0020, p = 0.41. Possible reasons for the larger test effect (not tested): final models fitted on all val detections instead of 4/5 in OOF, and 2.2× more test detections. In absolute terms the gain is small; the step from B1 to B4 (+0.040) is an order of magnitude larger.
- **Ordering B1 < B4 < MetaDetect + global < QARL holds for AUROC, ECE and D-ECE.** Global quality adds +0.0034 AUROC over MetaDetect; local ring contrast adds a further ≈ +0.0016 (point difference QARL − MetaDetect + global, no interval computed). Quality features alone (B6) are calibrated on average (ECE 0.047) but barely discriminate (AUROC 0.58).
- **Calibration is the clearest gain.** ECE −0.0144 and D-ECE −0.0114 versus B4, largest under severe low contrast (ECE 0.110 → 0.034). Temperature scaling (B2) removes less than half of B1's miscalibration. As in E8c, the ECE / D-ECE point estimates lie slightly outside their percentile intervals (bias of binned calibration errors); the sign is unaffected.
- **Labels.** The 90 % reliable target transfers to test for all learned methods (0.906–0.909); QARL has the highest coverage and captures the most incorrect detections. The unreliable group is purer on val (≈ 0.81–0.83) than on test (≈ 0.75 for all methods), i.e. the 80 % target does not fully transfer (val → test shift, not method-specific). *Correction (2026-12-21): this compared two different measures. On the same per-condition average the unreliable group is purer on test than on val (0.75 vs. 0.71), and on pooled, condition-balanced detections (the measure the threshold rule uses) the target is met (test 0.82, val 0.80). The 80 % target is missed only on the per-condition average, because thresholds are pooled over conditions.*
- **Remaining weak spots.** Severe Gaussian noise and severe motion blur keep ECE ≈ 0.07–0.09 for all methods (*corrected 2026-12-21: for the best learned methods; QARL 0.086 / 0.074, B4 0.136 / 0.089, B1 0.220 / 0.100*) (E8b: the motion blur part is largely a matching-IoU effect). Day images are harder for the detector and the QARL AUROC gain is not significant there (smaller subset).

## 2026-12-17 (Thu) — B3 MC Dropout (secondary baseline; `src/b3_train.py`, `src/b3_mc.py`, `src/b3_reliability.py`)

**Why.** Sec. 4 / E2: B3 is the multi-pass uncertainty baseline. It needs its own dropout-equipped detector, so its detections differ from the shared detections of B1–B6 / QARL. The question for the report: how much reliability does a T-pass method give, and at what cost, compared with the single-pass QARL.

**Setup (fixed before running).**
- **Detector:** YOLOv8n with `nn.Dropout(0.1)` inserted before the last 1×1 conv of each of the 6 Detect head branches (box cv2 and class cv3, 3 scales), added after loading the COCO weights. Training identical to the main detector (SGD, imgsz 800, batch 8, lr0 0.01, 100 epochs, same seeds 42 / 123 / 2026, deterministic, best.pt by hold-out fitness; official val / test unused).
- **MC inference:** dropout on (BatchNorm in eval mode), T = 10 passes as one batch of 10 copies of the letterboxed image; scores and boxes averaged per anchor (YOLOv8 predicts on a fixed grid, so no box clustering is needed). The mean predictions go through the main pipeline unchanged: confidence 0.25, greedy NMS IoU 0.70, one-to-one matching IoU 0.5, DontCare rule. Dropout masks are seeded per seed and condition (reproducible). Check: with p = 0 the output equals the main `det_val_clean_s42` table exactly.
- **MC features per kept box:** mean score, score std, std of x1 / x2 divided by box width and of y1 / y2 divided by box height (6 features).
- **B3 probability:** gradient boosting on the 6 MC features with exactly the B4 / QARL procedure (same image → fold map as the main run, grouped inner tuning, same grid, condition-balanced weights); val out-of-fold, test from a model tuned and fitted on all val of the same seed. `b3_raw` = MC mean score (uncalibrated reference).
- **Comparison:** each method on its own detections (AUROC, ECE per seed and condition, equal average over 16 conditions, mean over 3 seeds). Differences get a group bootstrap over original images (2,000 resamples, same image weights for all methods); detections are not paired, so these intervals are descriptive.

**Dropout detectors (hold-out, best epoch).**

| Seed | Best epoch | P | R | mAP50 | mAP50-95 | Train time |
|---|---|---|---|---|---|---|
| 42 | 94 | 0.891 | 0.900 | 0.928 | 0.517 | 1.03 h |
| 123 | 89 | 0.900 | 0.880 | 0.925 | 0.518 | 1.04 h |
| 2026 | 99 | 0.907 | 0.885 | 0.928 | 0.523 | 0.99 h |
| **mean** | | 0.899 | 0.888 | 0.927 | 0.519 | |

Same level as the main detectors (mAP50-95 0.519 ± 0.001). Detection at conf 0.25 / IoU 0.5 with the MC mean (test, mean over seeds): clean P 0.844 / R 0.926 (main 0.836 / 0.924); 15 corrupted P 0.754 / R 0.681 (main 0.739 / 0.676). Under moderate / severe Gaussian noise the seeds behave very differently (seed 42: many false positives, P 0.29 / 0.14 on test; seeds 123 / 2026: few detections, P 0.60–0.90), as for the main detectors (seed 2026 kept only 72 detections at severe Gaussian noise).

**Reliability (each method on its own detections; equal average over 16 conditions, mean over 3 seeds).**

| | B1 | B4 | QARL | B3 raw (MC mean) | **B3** |
|---|---|---|---|---|---|
| AUROC val | 0.829 | 0.861 | 0.863 | 0.833 | 0.839 |
| ECE val | 0.200 | 0.049 | 0.039 | 0.228 | 0.071 |
| AUROC test | 0.835 | 0.874 | **0.880** | 0.828 | 0.843 |
| ECE test | 0.205 | 0.048 | **0.034** | 0.233 | 0.065 |

*Correction (2026-12-22): two values that had been rounded twice: B4 AUROC test 0.875 → 0.874, B3 raw AUROC val 0.834 → 0.833.*

| Difference (test; group bootstrap over 578 images) | AUROC | ECE |
|---|---|---|
| QARL − B3 | **+0.0370** [+0.0285, +0.0441] | **−0.0310** [−0.0326, −0.0240] |
| B4 − B3 | +0.0319 [+0.0232, +0.0393] | −0.0166 [−0.0197, −0.0113] |
| B3 − B1 | +0.0077 [+0.0011, +0.0153] | −0.1402 [−0.1452, −0.1297] |
| B3 − B3 raw | +0.0147 [+0.0079, +0.0200] | −0.1685 [−0.1726, −0.1585] |

Val (290 images): QARL − B3 AUROC +0.0238 [+0.0136, +0.0332], ECE −0.0319 [−0.0336, −0.0201]; B3 − B1 AUROC +0.0104 [+0.0024, +0.0187]. Seed 42 alone (first run) gave the same picture (test QARL − B3 +0.034).

**Cost.** Laptop (RTX 3050 Ti), 10 passes as one batch: median 66 ms per image for the MC forward. On the Pi 5 CPU the passes cannot run in parallel; by E6 (detector 236.5 ms FP32) 10 passes would take ≈ 2.4 s per image versus 254 ms for the full QARL pipeline. This Pi figure is an estimate (10 × measured single-pass detector time), not measured.

**Findings.**
- **MC Dropout is clearly weaker than the single-pass learned methods.** B3 is below B4 and QARL on test in AUROC (−0.032 / −0.037) and ECE (+0.017 / +0.031), on val as well. Per test condition, B3's AUROC is below B4 and QARL in all 16 conditions and its ECE is above QARL in all 16 (vs. B4 lower only at moderate low resolution, 0.033 vs. 0.036). The largest gaps: severe low contrast (ECE 0.156 vs. QARL 0.034) and severe impulse noise (AUROC 0.904 vs. 0.973).
- **The MC uncertainty adds little to the raw score.** B3 − B1 AUROC is only +0.008 on test; the raw MC mean ranks worse than the single-pass score of the main detector (0.828 vs. 0.835). Most of B3's ECE gain over B1 comes from the learned calibration (B3 − B3 raw ECE −0.169), not from the uncertainty itself.
- **Not a detector-quality effect.** The dropout detectors match the main detectors on the hold-out and are slightly better on corrupted test images (P 0.754 vs. 0.739).
- **Cost–benefit.** B3 needs 10 forward passes (≈ 10× detector cost on a CPU edge device) and gives lower reliability than QARL, which adds ≈ 17 ms to one pass on the Pi. This supports the proposal's motivation for a single-pass reliability layer.
- **Limitations.** One dropout rate (0.1), one position (head, before the final convs) and T = 10 were tested, fixed before running; other choices could change B3. Comparison on different detection sets (descriptive intervals).

## 2026-12-18 (Fri) — Proposal gaps closed: test mAP (E1), risk–coverage, E7 on test

**Why.** A check of the revised proposal against the log found three items that the proposal names but that were not yet done: mAP on the test split (Sec. 8.1, E1), risk–coverage curves (Sec. 8.3) and E7 evaluated on the test split ("excluded … before testing", Sec. 9). All three use only finished models and predictions; nothing was tuned or changed from them. *Correction (2026-12-22): E7 on test needed newly fitted E7 models (fitted on val without motion blur), and the frozen protocol of 2026-12-17 had listed E7 as validation-only, so its test evaluation is a deviation from the protocol. The main models, thresholds and results were not changed.*

### E1 test mAP (`src/eval_detector.py --split test`)
`eval_detector.py` got a `--split` option (default val, unchanged). Ultralytics `val()` at conf 0.001, imgsz 800, 3 seeds × 16 conditions, 579 test images, 2,611 persons. Mean ± sd over seeds:

| Corruption | Level | mAP50 | mAP50-95 | % of clean (mAP50-95) |
|---|---|---|---|---|
| clean | – | 0.934 ± 0.003 | 0.522 ± 0.003 | 100 % |
| Gaussian noise | mild / moderate / severe | 0.874 / 0.419 / 0.143 | 0.459 / 0.191 / 0.052 | 88 / 37 / 10 % |
| Motion blur | mild / moderate / severe | 0.916 / 0.775 / 0.436 | 0.502 / 0.330 / 0.122 | 96 / 63 / 23 % |
| Low contrast | mild / moderate / severe | 0.927 / 0.904 / 0.740 | 0.518 / 0.493 / 0.370 | 99 / 94 / 71 % |
| Low resolution | mild / moderate / severe | 0.917 / 0.894 / 0.688 | 0.508 / 0.476 / 0.274 | 97 / 91 / 53 % |
| Impulse noise | mild / moderate / severe | 0.860 / 0.720 / 0.344 | 0.461 / 0.368 / 0.163 | 88 / 70 / 31 % |

- Same ordering as on val (Round 1 table): Gaussian noise most damaging (10 % of clean at severe), low contrast least (71 %). Clean test mAP50-95 0.522 ± 0.003 matches the hold-out (0.519) and val (0.518).
- Seeds disagree most under moderate / severe Gaussian noise (mAP50 sd 0.081 / 0.100 vs. 0.003 clean; seed 2026 severe mAP50 0.030), as on val.

### Risk–coverage (`src/risk_coverage.py`)
Detections accepted in order of decreasing p; risk = share incorrect among the accepted ones. Tied predictions are accepted together. AURC per seed and condition, equal average over 16 conditions, mean (sd) over seeds; lower is better. Figure: `runs/reliability/risk_coverage_<split>.png` (all conditions with equal weight; clean).

| Method | AURC test | risk @ 50 % coverage | risk @ 80 % | AURC val |
|---|---|---|---|---|
| B1 raw score | 0.1131 (0.0070) | 0.1053 | 0.1750 | 0.1240 |
| B6 quality only | 0.2212 (0.0028) | 0.2124 | 0.2334 | 0.2467 |
| B4 MetaDetect | 0.0985 (0.0088) | 0.0872 | 0.1605 | 0.1104 |
| MetaDetect + global | 0.0975 (0.0088) | 0.0856 | 0.1594 | 0.1105 |
| **QARL** | **0.0964** (0.0086) | **0.0843** | **0.1590** | **0.1101** |
| B3 MC Dropout (own detections) | 0.1062 (0.0540) | 0.0953 | 0.1600 | 0.1217 |

Risk at 100 % coverage (all detections) is 0.2546 on test for the shared detections and 0.2406 for B3's own detections.

- Same ordering as AUROC: QARL lowest, then MetaDetect + global, B4, B1; B6 barely better than accepting at random. At 50 % coverage QARL's accepted set is 8.4 % incorrect vs. 10.5 % for the raw score (test).
- Gains concentrate in degraded conditions (test AURC, B1 → QARL: severe Gaussian noise 0.218 → 0.156, severe impulse noise 0.562 → 0.488, severe motion blur 0.188 → 0.155); on clean and mild conditions all score-based curves nearly coincide (clean 0.035 for B1, B4, QARL).
- **B3 caveat.** AURC also depends on the base error rate of the detections. B3's dropout detectors make fewer errors under impulse noise (test AURC severe 0.355 vs. 0.488 for QARL) and many more under Gaussian noise for seed 42 (0.305 vs. 0.156), hence the large seed sd (0.054). B3's AURC therefore mixes detector quality with ranking quality and is not comparable to the shared-detection methods; AUROC / ECE (2026-12-17) are the fairer B3 comparison.

### E7 on the test split (`src/e7_test.py`)
Per seed and method, tuned and fitted once on all val detections of the 13 conditions without motion blur (B2 temperature likewise), applied to test; τhigh / τlow from the E7 val out-of-fold predictions of the 13 seen conditions, minimum support 100 (B1 unreliable label disabled for seed 42: 6 detections). No motion-blur image (val or test) influences a model, hyperparameter, temperature or threshold. "main" = the final test models (motion blur seen in val).

Test, motion blur only, equal average over the 3 levels, mean over seeds:

| Method | Setting | AUROC | ECE | Reliable precision | Reliable coverage | Incorrect within unreliable | Share of incorrect labelled unreliable |
|---|---|---|---|---|---|---|---|
| B1 | e7 / main | 0.801 / 0.801 | 0.170 / 0.170 | 0.872 / 0.877 | 0.774 / 0.755 | 0.645 / 0.633 | 0.028 / 0.004 |
| B2 | e7 / main | 0.801 / 0.801 | 0.100 / 0.102 | – | – | – | – |
| B4 | e7 / main | 0.824 / 0.833 | 0.052 / 0.047 | 0.861 / 0.876 | 0.850 / 0.801 | 0.718 / 0.732 | 0.348 / 0.346 |
| MetaDetect + global | e7 / main | 0.826 / 0.836 | 0.051 / 0.042 | 0.861 / 0.879 | 0.848 / 0.795 | 0.690 / 0.731 | 0.385 / 0.370 |
| QARL | e7 / main | 0.826 / 0.836 | 0.052 / 0.041 | 0.861 / 0.879 | 0.853 / 0.794 | 0.699 / 0.709 | 0.382 / 0.393 |

Paired group bootstrap (2,000 resamples of 407 original test images with motion-blur detections), 95 % CI:

| Difference | AUROC | ECE (negative = better) |
|---|---|---|
| QARL_e7 − B4_e7 | +0.0023 [−0.0002, +0.0050] | −0.0003 [−0.0032, +0.0039] |
| B4_e7 − B4_main | −0.0092 [−0.0126, −0.0058] | +0.0047 [+0.0010, +0.0094] |
| QARL_e7 − QARL_main | −0.0103 [−0.0142, −0.0063] | +0.0104 [+0.0057, +0.0155] |

Per level (E7, B1 / B4 / QARL): AUROC mild 0.892 / 0.897 / 0.900, moderate 0.812 / 0.838 / 0.839, severe 0.700 / 0.736 / 0.738; ECE mild 0.203 / 0.024 / 0.021, moderate 0.206 / 0.018 / 0.020, severe 0.100 / 0.113 / 0.113.

- **The val E7 findings hold on test.** Ranking transfers to the unseen degradation: the learned models stay above the raw score (0.826 vs. 0.801), with the gain at moderate and severe blur. Not seeing motion blur costs ≈ 0.01 AUROC (now detectable with the larger test set; val: ≈ 0.005, interval included 0).
- **Calibration transfers less well, and QARL loses its calibration advantage on unseen blur** (QARL_e7 − B4_e7 ECE −0.0003, interval includes 0; QARL's cost of not seeing blur +0.010 vs. +0.005 for B4), as on val. Consistent with the hypothesis that the global quality features help calibration by mapping image-quality levels to error rates seen in training.
- **Thresholds are too permissive on unseen blur:** reliable coverage rises (≈ 0.80 → 0.85) while reliable precision drops (0.876–0.879 → 0.861); the share of incorrect detections labelled unreliable stays about the same.

## 2026-12-22 (Tue) — External NMS vs. Ultralytics on INT8 outputs (`src/check_nms_int8.py`)

**Why.** Round 1 feedback item 7 asked to repeat the NMS check for the INT8 model. The INT8 ONNX model (seed 42) runs once per val image; the same raw output goes through our greedy NMS (`edge_infer.py`, the Pi code) and through Ultralytics' `non_max_suppression` (conf 0.25, IoU 0.70). Kept boxes are paired by IoU ≥ 0.9, as in the FP32 check. "Ties broken" = equal scores are first made distinct by a shift of 1e-6 per rank, identically for both NMS.

| Condition | Scores | Same box count (of 290) | Ours | Ultralytics | Paired IoU ≥ 0.9 | Paired IoU ≥ 0.5 | Unpaired boxes (with equal-score partner) |
|---|---|---|---|---|---|---|---|
| clean | as is | 287 | 1324 | 1323 | 1278 | 1322 | 91 (85) |
| gaussian_noise/severe | as is | 290 | 205 | 205 | 205 | 205 | 0 |
| motion_blur/moderate | as is | 285 | 993 | 994 | 960 | 991 | 67 (65) |
| impulse_noise/severe | as is | 276 | 4423 | 4427 | 4304 | 4418 | 242 (230) |
| all four | as is | 1138 of 1160 | 6945 | 6949 | 6747 (97.2 %) | 6936 (99.9 %) | 400 (380) |
| all four | ties broken | 1160 of 1160 | 6945 | 6945 | 6945 (100 %) | 6945 | 0 |

- INT8 scores take few distinct values, so overlapping candidates often have exactly the same score; which one is kept then depends only on the sort order. With ties broken the same way, all boxes are identical (coordinate and score difference 0), so the NMS logic is the same.
- The 20 unpaired boxes without an equal-score partner also disappear when ties are broken, i.e. they are follow-on effects of ties.
- Run on the laptop (x86). The INT8 model gives slightly different raw outputs on ARM, so this validates the NMS step, not the E4 boxes themselves.
- Output: `results/int8/nms_check/`.

### Next steps (updated 2026-12-22)
1. ~~Raw-output test~~ ✅  2. ~~External NMS with candidate groups~~ ✅  3. ~~Matching + detection table~~ ✅  4. ~~MetaDetect features~~ ✅
4b. ~~Grouped-CV gradient boosting, B1 vs. B4~~ ✅
5. ~~QARL features~~ ✅ (first results 2026-12-08). Statistics, thresholds, ECE, B2 ✅ (2026-12-08); E5 day/night ✅ (2026-12-09); E7 motion blur held out ✅ (2026-12-10). D-ECE ✅ (2026-12-10). Pi smoke test ✅ (2026-12-12). INT8 detections on the Pi ✅ (2026-12-12). E4 INT8 reliability chain + FP32 comparison ✅ (2026-12-12). E6 edge efficiency ✅ (2026-12-14). E8 95 % target and matching IoU 0.3 ✅ (2026-12-14). E8 confidence 0.01 ✅ (2026-12-15). Test protocol frozen (2026-12-17). Test-set final run (FP32) ✅ (2026-12-17). B3 MC Dropout ✅ (2026-12-17). Test mAP, risk–coverage, E7 on test ✅ (2026-12-18). NMS check on INT8 ✅ (2026-12-22). QARL features: Laplacian blur, noise residual, global contrast, local ring contrast (1.5× box minus interior) → B6 (quality only) and QARL.
6. ~~Grouped 5-fold CV gradient boosting with inner tuning; thresholds τhigh / τlow; B1/B2 baselines; E2, E3, E5, E7~~ ✅
7. ~~B3 MC Dropout, INT8 + Raspberry Pi 5 (E4, E6), E8~~ ✅. Not done (optional): B5 Deep Ensemble, INT8 on the test split.
