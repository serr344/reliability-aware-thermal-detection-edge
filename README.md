# Reliability-Aware Thermal Person Detection at the Edge

Thermal person detectors used in search and rescue (SAR) often give high confidence to wrong detections, especially on degraded images. This project fine-tunes **YOLOv8n** on the Person class of **HIT-UAV** and adds **QARL** (Quality-Aware Reliability Layer): a single-pass gradient-boosting model that estimates, for every detection, the probability that it is correct, and labels it **reliable**, **uncertain** or **unreliable**. QARL uses the detector's own candidate-group features (MetaDetect) plus global image-quality and local thermal-contrast features. Everything runs on a **Raspberry Pi 5**, in FP32 and INT8.

Capstone project, Servet Kara (2211051008). The dated log with every run, decision and result is [`docs/PROGRESS.md`](docs/PROGRESS.md).

![Plain YOLO vs. B4 vs. QARL labels under severe low contrast](results/figures/demo_b_disagree_low_contrast.png)

## Method and evaluation

**Pipeline.** YOLOv8n is fine-tuned on clean training images and run without built-in NMS. Our own greedy NMS (confidence 0.25, IoU 0.70) keeps, for every detected box, the candidate boxes it suppressed. A gradient-boosting classifier then predicts p(correct) for every box from:
- **MetaDetect features** (46 per box): score, box geometry, and statistics of the suppressed candidate group (count, score, IoU and size spread).
- **QARL additions** (5 per box): global image quality (Laplacian variance for blur, median-filter residual for noise, intensity std for contrast) and local thermal contrast (mean intensity inside the box minus a surrounding ring, signed and absolute).

**Correct detection.** One-to-one matching with a ground-truth person at IoU ≥ 0.5, by descending score. Duplicates and unmatched boxes are incorrect. An unmatched box with ≥ 50 % of its area inside a DontCare region is ignored. Persons with no detection are counted as missed; they get no reliability score.

**Labels.** Two thresholds on p are chosen on validation data: τhigh gives the largest *reliable* group with ≥ 90 % correct detections, τlow the largest *unreliable* group with ≥ 80 % incorrect detections; everything in between is *uncertain*. A label is disabled if its validation group has fewer than 100 detections. Labels never remove a detection.

**Baselines.** B1, B2, B4, B6 and QARL use the same detections; B4, B6 and QARL also share the classifier, folds and tuning budget, so only their inputs differ. B3 needs its own dropout detector.

| ID | Method | Input |
|---|---|---|
| B1 | Raw score | detector confidence |
| B2 | Temperature scaling | confidence, one fitted temperature |
| B3 | MC Dropout | own dropout detector, 10 passes, mean/std features |
| B4 | MetaDetect | 46 candidate-group features |
| B6 | Image quality only | 3 global quality features (same value for all boxes of an image) |
| QARL | MetaDetect + quality + local contrast | 51 features |

**Data and degradations.** HIT-UAV Person class, official splits. A 10 % training hold-out is used only for detector selection, *val* (290 images) only for fitting the reliability layer and thresholds, and *test* (579 images) only for the final evaluation. Val and test images get five synthetic degradations at three levels:

| Degradation | Mild / moderate / severe |
|---|---|
| Gaussian noise | σ = 5 / 15 / 25 |
| Motion blur | 3 / 7 / 11 px line kernel |
| Low contrast | α = 0.75 / 0.50 / 0.25 around the image mean |
| Low resolution | 0.75× / 0.50× / 0.25× down, bilinear up |
| Impulse noise | 0.05 / 0.1 / 0.2 % of pixels |

**Protocol.** Reliability models are fitted with 5-fold cross-validation grouped by original image (an image and its 15 degraded copies are always in the same fold), with nested 3-fold tuning and equal weight per condition. Every metric is computed per seed (42, 123, 2026) and condition, averaged with equal weight over the 16 conditions, then over seeds. **AUROC** measures how well p separates correct from incorrect detections (not detection accuracy); **ECE** (15 bins) measures whether p matches the observed share of correct detections. The primary comparison (QARL − B4 AUROC) uses a paired bootstrap and permutation test over original images. The test protocol was committed before the first test detection.

## Main results (test split, final)

Test split, 579 images × (clean + 5 corruptions × 3 severities), 3 detector seeds, 125,392 scored detections. Metrics are averaged with equal weight over the 16 conditions, then over seeds. The main test run was done once, under a protocol committed before the first test detection (commit `c936d7a`). MC Dropout (B3), test mAP, risk–coverage and E7 on test were added afterwards without changing the main models or thresholds; the protocol had planned E7 on validation only.

| Method | Passes | AUROC ↑ | ECE ↓ | Reliable precision / coverage (90 % target) | Incorrect detections labelled unreliable |
|---|---|---|---|---|---|
| B1 raw score | 1 | 0.835 | 0.205 | 0.891 / 0.659 | 0.5 % |
| B2 temperature scaling | 1 | 0.835 | 0.121 | – | – |
| B3 MC Dropout (T = 10, own detector) | 10 | 0.843 | 0.065 | – | – |
| B4 MetaDetect | 1 | 0.874 | 0.048 | 0.906 / 0.707 | 49.6 % |
| B6 image quality only | 1 | 0.584 | 0.047 | disabled | 5.4 % |
| **QARL** | 1 | **0.880** | **0.034** | **0.909 / 0.725** | **52.8 %** |

- **Primary test** (pre-registered): QARL − B4 AUROC **+0.0051**, 95 % CI [+0.0028, +0.0073], paired group permutation **p = 0.0036**. The gain is small; the step from the raw score to MetaDetect (+0.040) is much larger.
- **Calibration** is the clearest gain: ECE 0.034 vs. 0.048 (B4) and 0.205 (raw score).
- **Raspberry Pi 5** (E6): full QARL pipeline **3.94 FPS in FP32** and **6.98 FPS in INT8**. QARL adds about 15–18 ms per image (+7 % FP32, +12 % INT8). Peak memory is under 300 MB.
- **INT8** (E4, val) does not measurably reduce reliability and is about 1.8× faster end to end.
- **Unseen degradation** (E7, motion blur held out): the ranking transfers, but QARL's calibration advantage over B4 disappears.

Per-condition results are in `results/` and `docs/PROGRESS.md`.

## Repository layout

```
src/                 all code (one script per step, see the table below)
docs/PROGRESS.md     dated log: every run, decision, deviation and result
results/             small result files copied from runs/ (summary tables, figures); see below
requirements.txt     laptop environment
```

`data/`, `runs/` and `weights/` are not in the repository because of their size (runs/ is about 2.5 GB, mostly per-detection tables). They are recreated by the scripts below. `py src/collect_results.py` copies the small summary tables and figures from `runs/` to `results/`, which is committed. The trained detector weights (three main YOLOv8n seeds and three MC Dropout detectors) are in the [v1.0 release](https://github.com/serr344/reliability-aware-thermal-detection-edge/releases/tag/v1.0).

## Setup

Laptop (training and analysis): Windows, Python 3.13, PyTorch 2.14 with CUDA, Ultralytics 8.4.178, RTX 3050 Ti (4 GB).

```
pip install -r requirements.txt
```

Raspberry Pi 5 (2 GB RAM, Raspberry Pi OS 64-bit, Python 3.13) only needs:

```
pip install onnxruntime numpy opencv-python-headless scikit-learn
```

Data: download HIT-UAV ([Suo et al., 2023](https://doi.org/10.1038/s41597-023-02066-6)) and unpack the `normal_json` version to `data/raw/hit-uav/normal_json/`.

## How to reproduce

Run every command from the repository root. On Windows use `py`, on Linux `python3`. Seeds are 42, 123 and 2026 throughout.

**1. Data, detector, corruptions**

```
py src/prepare_person.py                                   # Person-only YOLO labels, 10 % training hold-out
py src/train.py --imgsz 800 --batch 8 --lr0 0.01 --tag final   # 3 seeds (setting chosen on the hold-out)
py src/corrupt.py --pilot                                  # training-only severity pilot
py src/corrupt.py                                          # 15 corrupted copies of val and test
py src/eval_detector.py --split val                        # E1 mAP (add --split test for the final run)
```

**2. Detections, features, reliability (validation, out-of-fold)**

```
py src/match.py --all            # external NMS + matching, 16 conditions x 3 seeds
py src/check_nms.py              # external NMS vs. Ultralytics
py src/features.py               # 46 MetaDetect features
py src/quality.py                # global quality + local ring contrast
py src/reliability.py            # B1, B2, B4, B6, MetaDetect + global, QARL (grouped nested CV)
py src/stats.py                  # bootstrap / permutation tests, ECE
py src/thresholds.py             # tau_high / tau_low and three-level labels
py src/dece.py
py src/daynight.py               # E5
py src/e7_motion_blur.py         # E7 (motion blur held out)
```

**3. Final test run** (protocol in `docs/PROGRESS.md`, 17 Dec 2026)

```
py src/match.py --split test --all
py src/features.py --split test
py src/quality.py --split test
py src/final_test.py
py src/final_test.py --target-high 0.95
py src/stats.py --split test
py src/dece.py --split test
py src/daynight.py --split test
py src/eval_detector.py --split test
py src/risk_coverage.py --split test
py src/e7_test.py
```

**4. B3 MC Dropout**

```
py src/b3_train.py --seeds 42 123 2026
py src/b3_mc.py --split val --seed 42        # repeat for each seed, and with --split test
py src/b3_reliability.py
```

**5. Edge: INT8 and Raspberry Pi 5 (E4, E6)**

```
py src/export_edge.py --seeds 42 123 2026    # laptop: NMS-free ONNX, static INT8, Pi bundle
py src/check_nms_int8.py                     # laptop: our NMS vs. Ultralytics NMS on INT8 outputs
py src/pack_val_images.py                    # laptop: val images for the Pi
python3 pi_detect.py                         # Pi, inside pi_bundle/: INT8 detections (E4)
py src/label_edge.py                         # laptop: label the Pi detections, then the chain with --run int8
py src/e4_compare.py
py src/fit_deploy.py                         # laptop: training matrix for the timed classifiers
python3 pi_bench.py --precision int8         # Pi: E6 timing (then --precision fp32)
```

**6. Sensitivity (E8) and figures**

```
py src/label_edge.py --from-tables fp32 --match-iou 0.3 --run e8_iou03
py src/match.py --all --conf 0.01 --run e8_conf001
py src/thresholds.py --target-high 0.95
py src/figures.py                            # figures and demo panels -> runs/figures/
py src/collect_results.py                    # small result files -> results/
```

For E8, run the reliability chain (`features`, `quality`, `reliability`, `stats`, `thresholds`, `dece`) with the same `--run` value.

## Code map

| Script | Purpose |
|---|---|
| `prepare_person.py` | HIT-UAV to YOLO format (Person only), training hold-out |
| `train.py` | YOLOv8n training per seed; selection on the hold-out only |
| `corrupt.py`, `pilot_eval.py` | 5 corruptions × 3 levels; training-only pilot |
| `eval_detector.py` | E1 mAP per condition |
| `detections.py`, `check_nms.py`, `check_nms_int8.py` | raw candidates + greedy NMS that keeps candidate groups; check against Ultralytics (FP32, INT8) |
| `match.py` | one-to-one matching (IoU 0.5, DontCare rule), detection tables |
| `features.py`, `quality.py` | MetaDetect features; QARL quality and local-contrast features |
| `reliability.py`, `stats.py`, `thresholds.py`, `dece.py` | grouped nested-CV fitting, statistics, labels, calibration |
| `daynight.py`, `e7_motion_blur.py`, `e7_test.py`, `risk_coverage.py` | E5, E7, risk–coverage |
| `final_test.py` | final models on val, frozen thresholds, test labels and metrics |
| `b3_train.py`, `b3_mc.py`, `b3_reliability.py` | B3 MC Dropout |
| `export_edge.py`, `edge_infer.py`, `edge_features.py`, `pi_*.py`, `fit_deploy.py`, `label_edge.py`, `e4_compare.py` | INT8 export, Pi inference and timing, E4 |
| `qarl_plus*.py` | exploratory QARL+ (val only) |
| `figures.py` | report figures and demo panels |
| `collect_results.py` | copies summary tables and figures from runs/ to results/ |
| `paths.py` | output folders per run variant (`fp32`, `int8`, `e8_*`) |

## Limitations

- The degradations are synthetic and applied one at a time; real sensor degradations can differ and combine.
- A detection-level score cannot flag persons the detector missed (recall falls to 0.02–0.16 under severe Gaussian noise).
- Differences between the learned methods are small (≈ 0.005 AUROC); the same comparison on validation alone was not significant.
- Many confident errors are boxes 1–2 px off on ≈ 10 px persons (IoU just under 0.5); with matching IoU 0.3 every method gains ≈ 0.04 AUROC.
- HIT-UAV has no sequence ids, so nearby frames of one flight can fall into different folds and bootstrap groups.
- INT8 (E4) and the sensitivity runs (E8) were evaluated on validation only.

The full write-up (method, all experiments, discussion) is the capstone report; this repository's `docs/PROGRESS.md` holds the dated record behind every number.

## Dataset and license

HIT-UAV: J. Suo et al., "HIT-UAV: A high-altitude infrared thermal dataset for unmanned aerial vehicle-based object detection", *Scientific Data* 10, 227 (2023). The dataset is not redistributed here; see its own license.
