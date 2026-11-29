"""Convert HIT-UAV (normal_json) to YOLO format, Person class only.

Split usage (proposal, Sec. 7):
  train   -> detector training (official train minus a small fixed hold-out)
  holdout -> detector selection only (input size, batch, lr, checkpoint)
  val     -> reliability fitting / calibration / thresholds (never seen by detector training)
  test    -> final evaluation only
Person-free images are kept as background. DontCare boxes are not written as labels;
they stay in the raw JSON and are handled at matching time.
"""
import json
import random
import shutil
from pathlib import Path

RAW = Path("data/raw/hit-uav/normal_json")
OUT = Path("data/processed/hit-uav-person")
PERSON_ID = 0
HOLDOUT_FRAC = 0.10
HOLDOUT_SEED = 42  # fixed once; the same hold-out is used for all three training seeds


def load(split):
    d = json.load(open(RAW / "annotations" / f"{split}.json"))
    boxes = {}
    for a in d["annotation"]:
        if a["category_id"] == PERSON_ID:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
    return d["images"], boxes


def write(images, boxes, src_split, dst_split):
    img_dir, lbl_dir = OUT / "images" / dst_split, OUT / "labels" / dst_split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n_box = n_empty = n_night = 0
    for im in images:
        W, H = im["width"], im["height"]
        lines = [f"0 {(x + w/2)/W:.6f} {(y + h/2)/H:.6f} {w/W:.6f} {h/H:.6f}"
                 for x, y, w, h in boxes.get(im["id"], []) if w > 0 and h > 0]
        n_box += len(lines)
        n_empty += not lines
        n_night += im["filename"].startswith("1_")
        shutil.copy2(RAW / src_split / im["filename"], img_dir / im["filename"])
        (lbl_dir / (Path(im["filename"]).stem + ".txt")).write_text("\n".join(lines))
    return len(images), n_box, n_empty, n_night


if OUT.exists():
    shutil.rmtree(OUT)  # rebuild from scratch so no stale files leak between splits

stats = {}
train_imgs, train_boxes = load("train")
# hold-out stratified by day/night (first filename field)
rng = random.Random(HOLDOUT_SEED)
holdout = []
for flag in ("0_", "1_"):
    group = sorted([im for im in train_imgs if im["filename"].startswith(flag)], key=lambda i: i["filename"])
    holdout += rng.sample(group, round(len(group) * HOLDOUT_FRAC))
hold_ids = {im["id"] for im in holdout}
stats["train"] = write([im for im in train_imgs if im["id"] not in hold_ids], train_boxes, "train", "train")
stats["holdout"] = write(holdout, train_boxes, "train", "holdout")
(OUT / "holdout_list.txt").write_text("\n".join(sorted(im["filename"] for im in holdout)))
for split in ("val", "test"):
    stats[split] = write(*load(split), split, split)

# Detector training sees only train; its validation during training is the hold-out.
(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/holdout\n"
    "test: images/test\nnames:\n  0: person\n")

print(f"{'split':<8}{'images':>8}{'person_boxes':>14}{'empty':>8}{'night':>8}")
for s, (n, b, e, ng) in stats.items():
    print(f"{s:<8}{n:>8}{b:>14}{e:>8}{ng:>8}")
