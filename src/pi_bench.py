"""E6, Raspberry Pi side: edge efficiency of the detector and the reliability layer (proposal Sec. 8 item 4).

Batch size 1, after warm-up, one precision per run (so the peak memory belongs to that precision only).
Per image, each stage is timed separately (time.perf_counter, ms):
  read      cv2.imread                                  pre      letterbox + to tensor
  infer     ONNX Runtime                                post     decode boxes + undo letterbox
  nms       greedy NMS with candidate groups            meta     46 MetaDetect features (B4 and QARL)
  quality   global quality + local ring contrast (QARL extra)
  clf_b4 / clf_qarl   gradient-boosting predict_proba on all kept boxes of the image
Pipelines: detector = read + pre + infer + post + nms; B4 = detector + meta + clf_b4;
           QARL = detector + meta + quality + clf_qarl. FPS = 1000 / mean pipeline time.
The reliability models are fitted here from deploy/train_<precision>_s<seed>.npz (made by fit_deploy.py on the
laptop; fitting is not timed). Also logged: peak resident memory, CPU temperature / frequency, throttling flags,
model sizes, library versions.

Images: the same random subset (seed 0) of val images in every condition (default 100 of 290) x 16 conditions.
Output: out/bench/bench_<precision>_s<seed>.csv (one row per image) and .json (summary + system info)

Run inside pi_bundle/:
  python3 pi_bench.py --precision int8
  python3 pi_bench.py --precision fp32
"""
import argparse
import json
import pickle
import platform
import resource
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from edge_features import meta_features, quality_features
from edge_infer import letterbox, scale_boxes, to_input, greedy_nms
from pi_detect import CLEAN, CONDITIONS, CONF, image_path

STAGES = ["read", "pre", "infer", "post", "nms", "meta", "quality", "clf_b4", "clf_qarl"]
PIPES = {"detector": ["read", "pre", "infer", "post", "nms"],
         "b4": ["read", "pre", "infer", "post", "nms", "meta", "clf_b4"],
         "qarl": ["read", "pre", "infer", "post", "nms", "meta", "quality", "clf_qarl"]}


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024      # Linux: KB -> MB


def read_sys(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def system_state():
    t = read_sys("/sys/class/thermal/thermal_zone0/temp")
    f = read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    try:
        thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        thr = None
    return {"temp_c": float(t) / 1000 if t else None, "freq_mhz": float(f) / 1000 if f else None, "throttled": thr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-cond", type=int, default=100, help="images per condition (0 = all 290)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()

    import onnxruntime as ort
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    mem0 = peak_mb()
    model_path = Path("models") / f"yolov8n_s{a.seed}_{a.precision}.onnx"
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    d = np.load(Path("deploy") / f"train_{a.precision}_s{a.seed}.npz")
    params = json.loads(str(d["params"]))
    clf, fit_s = {}, {}
    for m in ["b4", "qarl"]:
        t0 = time.perf_counter()
        clf[m] = HistGradientBoostingClassifier(max_iter=400, random_state=0, **params[m]).fit(
            d[f"X_{m}"], d["y"], sample_weight=d["w"])
        fit_s[m] = time.perf_counter() - t0
        print(f"fitted {m}: {params[m]}, {d[f'X_{m}'].shape[0]} detections, {fit_s[m]:.1f} s", flush=True)
    mem_loaded = peak_mb()

    names = sorted(p.name for p in CLEAN.glob("*.jpg"))
    if a.per_cond:
        names = sorted(np.random.default_rng(0).choice(names, a.per_cond, replace=False).tolist())

    def run(img_path):
        t = {}
        t0 = time.perf_counter(); img0 = cv2.imread(str(img_path))
        t1 = time.perf_counter(); img = letterbox(img0); x = to_input(img)
        t2 = time.perf_counter(); raw = sess.run(None, {in_name: x})[0][0].T
        t3 = time.perf_counter()
        xy, wh = raw[:, :2], raw[:, 2:4]
        boxes = scale_boxes(img.shape[:2], np.concatenate([xy - wh / 2, xy + wh / 2], 1), img0.shape[:2])
        t4 = time.perf_counter(); kept = greedy_nms(boxes, raw[:, 4], conf=CONF)
        t5 = time.perf_counter(); fm = meta_features(kept)
        t6 = time.perf_counter(); fq = quality_features(img0, kept)
        t7 = time.perf_counter()
        if kept:
            clf["b4"].predict_proba(fm)
        t8 = time.perf_counter()
        if kept:
            clf["qarl"].predict_proba(np.hstack([fm, fq]))
        t9 = time.perf_counter()
        for k, (s, e) in zip(STAGES, [(t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5), (t5, t6), (t6, t7),
                                      (t7, t8), (t8, t9)]):
            t[k] = (e - s) * 1000
        return t, len(kept)

    for n in names[:a.warmup]:
        run(image_path("clean", n))
    state0 = system_state()
    print(f"warm-up done; {len(names)} images x {len(CONDITIONS)} conditions; {state0}", flush=True)

    rows, states = [], []
    t_all = time.time()
    for c in CONDITIONS:
        for n in names:
            t, n_det = run(image_path(c, n))
            rows.append({"condition": c, "image": n, "n_det": n_det, **t})
        st = system_state()
        states.append({"condition": c, **st})
        r = [x for x in rows if x["condition"] == c]
        print(f"{c:<24} qarl median {np.median([sum(x[k] for k in PIPES['qarl']) for x in r]):6.1f} ms  "
              f"mean det {np.mean([x['n_det'] for x in r]):5.1f}  {st['temp_c']} C  {st['freq_mhz']} MHz  "
              f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)

    out = Path("out/bench"); out.mkdir(parents=True, exist_ok=True)
    stem = f"bench_{a.precision}_s{a.seed}"
    with open(out / f"{stem}.csv", "w", encoding="utf-8") as f:
        f.write(",".join(["condition", "image", "n_det"] + STAGES) + "\n")
        for r in rows:
            f.write(",".join([r["condition"], r["image"], str(r["n_det"])] + [f"{r[k]:.3f}" for k in STAGES]) + "\n")

    def stat(v):
        v = np.asarray(v)
        return {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}

    summary = {
        "stages_ms": {k: stat([r[k] for r in rows]) for k in STAGES},
        "pipelines_ms": {p: stat([sum(r[k] for k in ks) for r in rows]) for p, ks in PIPES.items()},
        "mean_detections": float(np.mean([r["n_det"] for r in rows])),
        "peak_rss_mb": {"start": mem0, "after_loading": mem_loaded, "end": peak_mb()},
        "model_size_mb": {"detector_onnx": model_path.stat().st_size / 2 ** 20,
                          **{f"clf_{m}": len(pickle.dumps(clf[m])) / 2 ** 20 for m in clf}},
        "clf_fit_s": fit_s, "clf_params": params,
        "system": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
                   "onnxruntime": ort.__version__, "sklearn": sklearn.__version__, "opencv": cv2.__version__,
                   "numpy": np.__version__, "threads": a.threads, "images_per_condition": len(names),
                   "warmup": a.warmup, "state_before": state0, "states": states},
    }
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=1))

    print(f"\n{a.precision}, seed {a.seed}: {len(rows)} images, mean {summary['mean_detections']:.1f} detections per image")
    print(f"{'stage':<10}{'mean':>8}{'median':>8}{'p95':>8}  ms")
    for k in STAGES:
        s = summary["stages_ms"][k]
        print(f"{k:<10}{s['mean']:8.2f}{s['median']:8.2f}{s['p95']:8.2f}")
    det = summary["pipelines_ms"]["detector"]["mean"]
    for p in PIPES:
        s = summary["pipelines_ms"][p]
        extra = "" if p == "detector" else f"   overhead vs detector +{s['mean'] - det:.1f} ms ({(s['mean'] / det - 1) * 100:.1f} %)"
        print(f"pipeline {p:<9} mean {s['mean']:7.1f} ms  median {s['median']:7.1f}  p95 {s['p95']:7.1f}  "
              f"FPS {1000 / s['mean']:5.2f}{extra}")
    m = summary["peak_rss_mb"]
    print(f"peak RSS: {m['end']:.0f} MB (after loading {m['after_loading']:.0f} MB)")
    print("model size: " + ", ".join(f"{k} {v:.2f} MB" for k, v in summary["model_size_mb"].items()))
    temps = [s["temp_c"] for s in states if s["temp_c"] is not None]
    if temps:
        print(f"CPU temperature {min(temps):.1f}-{max(temps):.1f} C; throttled flags at end: {states[-1]['throttled']}")
    print(f"-> {out / stem}.csv / .json")


if __name__ == "__main__":
    main()
