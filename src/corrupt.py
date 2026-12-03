"""Synthetic thermal degradations (proposal Sec. 6.2, Table 1).

Applies 5 corruptions x 3 severities to the val and test splits at original resolution.
Boxes are unchanged (image size is preserved), so labels are copied as-is.
Output: data/corrupted/<corruption>/<level>/{images,labels}/<split>/ + data.yaml per condition.
Images are written as PNG so JPEG re-compression does not alter the corruption.

Usage:
  py src/corrupt.py --pilot         # training-only visual pilot (Sec. 6.2), writes a preview grid
  py src/corrupt.py                 # full val + test generation
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np

SRC = Path("data/processed/hit-uav-person")
OUT = Path("data/corrupted")
LEVELS = ["mild", "moderate", "severe"]

# Table 1 settings (frozen after the pilot)
PARAMS = {
    "gaussian_noise": [5, 15, 25],          # sigma on 0-255
    "motion_blur":    [3, 7, 11],           # kernel length (px)
    "low_contrast":   [0.75, 0.50, 0.25],   # alpha in I' = mu + alpha (I - mu)
    "low_resolution": [0.75, 0.50, 0.25],   # downsampling factor
    # fraction of pixels; proposal planned 0.5/1/2 %, lowered 10x after the pilot
    # (all three planned levels gave ~0 % of clean mAP on the hold-out, see docs/PROGRESS.md)
    "impulse_noise":  [0.0005, 0.001, 0.002],
}
BLUR_ANGLES = [0, 45, 90, 135]


def rng_for(name, corruption, level):
    """Fixed, reproducible RNG per (image, corruption, level)."""
    h = hashlib.sha256(f"{name}|{corruption}|{level}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def gaussian_noise(img, sigma, rng):
    out = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def motion_blur(img, length, rng):
    angle = BLUR_ANGLES[rng.integers(len(BLUR_ANGLES))]
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0                       # horizontal line
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= k.sum()                                  # normalised
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def low_contrast(img, alpha, rng):
    mu = img.astype(np.float32).mean()
    out = mu + alpha * (img.astype(np.float32) - mu)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def low_resolution(img, factor, rng):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * factor)), max(1, round(h * factor))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def impulse_noise(img, frac, rng):
    out = img.copy()
    n = int(round(frac * img.size))
    idx = rng.choice(img.size, size=n, replace=False)   # distinct pixels
    flat = out.reshape(-1)
    flat[idx[: n // 2]] = 0                              # half black
    flat[idx[n // 2:]] = 255                             # half white
    return out


FUNCS = {"gaussian_noise": gaussian_noise, "motion_blur": motion_blur,
         "low_contrast": low_contrast, "low_resolution": low_resolution,
         "impulse_noise": impulse_noise}


def apply(img, name, corruption, li):
    return FUNCS[corruption](img, PARAMS[corruption][li], rng_for(name, corruption, LEVELS[li]))


def pilot(n_images=3):
    """Visual check on TRAINING images only: rows = corruptions, cols = clean + 3 levels."""
    imgs = sorted((SRC / "images" / "train").glob("*.jpg"))
    picks = [imgs[i] for i in np.linspace(0, len(imgs) - 1, n_images).astype(int)]
    out_dir = Path("runs/corruption_pilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in picks:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        rows = []
        for c in FUNCS:
            tiles = [img] + [apply(img, p.name, c, li) for li in range(3)]
            tiles = [cv2.putText(t.copy(), lbl, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
                     for t, lbl in zip(tiles, ["clean"] + [f"{c} {LEVELS[i]}" for i in range(3)])]
            rows.append(np.hstack(tiles))
        grid = np.vstack(rows)
        cv2.imwrite(str(out_dir / f"pilot_{p.stem}.png"), cv2.resize(grid, None, fx=0.5, fy=0.5))
    print("pilot grids written to", out_dir)


def generate(splits=("val", "test")):
    if OUT.exists():
        shutil.rmtree(OUT)
    for c in FUNCS:
        for li, lvl in enumerate(LEVELS):
            root = OUT / c / lvl
            for split in splits:
                (root / "images" / split).mkdir(parents=True, exist_ok=True)
                (root / "labels" / split).mkdir(parents=True, exist_ok=True)
                for p in sorted((SRC / "images" / split).glob("*.jpg")):
                    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    cv2.imwrite(str(root / "images" / split / (p.stem + ".png")), apply(img, p.name, c, li))
                    shutil.copy2(SRC / "labels" / split / (p.stem + ".txt"), root / "labels" / split)
            (root / "data.yaml").write_text(
                f"path: {root.resolve().as_posix()}\ntrain: images/val\nval: images/val\ntest: images/test\nnames:\n  0: person\n")  # train key required by Ultralytics, unused
            print(f"{c:<15} {lvl:<9} done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    pilot() if args.pilot else generate()
