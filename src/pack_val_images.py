"""Pack the val images (clean + 15 corrupted conditions) into one tar for the Raspberry Pi (E4).

Only val is packed (test stays on the laptop until the final runs). Paths inside the tar are the same as
in the project, so extracting it inside pi_bundle/ gives pi_detect.py the layout it expects.
Also copies the current src/edge_infer.py and src/pi_detect.py into the bundle.

Usage: py src/pack_val_images.py        -> runs/edge/val_images.tar (~0.5 GB)
"""
import shutil
import tarfile
from pathlib import Path

BUNDLE = Path("runs/edge/pi_bundle")
OUT = Path("runs/edge/val_images.tar")


def main():
    files = sorted(Path("data/processed/hit-uav-person/images/val").glob("*.jpg"))
    for c in sorted(Path("data/corrupted").glob("*/*/images/val")):
        files += sorted(c.glob("*.png"))
    with tarfile.open(OUT, "w") as t:
        for f in files:
            t.add(f, arcname=f.as_posix())
    for s in ["edge_infer.py", "pi_detect.py"]:
        shutil.copy(Path("src") / s, BUNDLE / s)
    print(f"{len(files)} images (expected 290 x 16 = 4640) -> {OUT} ({OUT.stat().st_size / 1e9:.2f} GB)")
    print(f"copied edge_infer.py, pi_detect.py -> {BUNDLE}")


if __name__ == "__main__":
    main()
