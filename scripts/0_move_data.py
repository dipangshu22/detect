"""
STEP 0 — Move Downloaded Data from C Drive to Project Folder on D Drive
Run this ONCE before running any other scripts.

Run: python scripts/0_move_data.py
"""

import shutil
import random
from pathlib import Path

SEED = 42
random.seed(SEED)
VAL_SPLIT = 0.2

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(r"D:\ml projects\car_bike_mountain_road_detection\detector_project")
DATASET_DIR = PROJECT_DIR / "dataset"
FIFTYONE_DIR = Path(r"C:\Users\91700\fiftyone")

# ── Create folder structure ───────────────────────────────────────────────────
for split in ["train", "val"]:
    (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

print(f"✓ Dataset folder ready at: {DATASET_DIR}")


# ── Helper: find all images recursively under a root ─────────────────────────
def find_images(root: Path) -> list[Path]:
    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        images.extend(root.rglob(ext))
    return images


# ── Helper: find label file for an image ─────────────────────────────────────
def find_label(img: Path, label_roots: list[Path]) -> Path | None:
    for root in label_roots:
        lbl = root / (img.stem + ".txt")
        if lbl.exists():
            return lbl
    return None


# ── Helper: copy images + labels from a source folder ────────────────────────
def move_from_source(name: str, img_roots: list[Path], lbl_roots: list[Path]) -> int:
    # Collect all images from all possible root paths
    all_images = []
    for root in img_roots:
        if root.exists():
            found = find_images(root)
            print(f"   Found {len(found)} images in {root}")
            all_images.extend(found)
        else:
            print(f"   ✗ Path not found: {root}")

    if not all_images:
        print(f"   ✗ No images found for [{name}]. Skipping.")
        return 0

    moved = 0
    for img in all_images:
        split = "val" if random.random() < VAL_SPLIT else "train"

        # Copy image
        dest_img = DATASET_DIR / "images" / split / img.name
        if dest_img.exists():
            # Avoid overwriting — rename with source prefix
            dest_img = DATASET_DIR / "images" / split / f"{name}_{img.name}"
        shutil.copy2(img, dest_img)

        # Copy label if found, else create empty label file
        dest_lbl = DATASET_DIR / "labels" / split / (dest_img.stem + ".txt")
        lbl = find_label(img, lbl_roots)
        if lbl:
            shutil.copy2(lbl, dest_lbl)
        else:
            dest_lbl.touch()

        moved += 1

    return moved


# ─────────────────────────────────────────────────────────────────────────────
# COCO — car, bicycle, motorcycle
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/2] Moving COCO images (car, bicycle, motorcycle)...")
coco_img_roots = [
    FIFTYONE_DIR / "coco-2017" / "train" / "data",
    FIFTYONE_DIR / "coco-2017" / "train",
    FIFTYONE_DIR / "coco-2017",
]
coco_lbl_roots = [
    FIFTYONE_DIR / "coco-2017" / "train" / "labels",
    FIFTYONE_DIR / "coco-2017" / "labels",
]
n = move_from_source("coco", coco_img_roots, coco_lbl_roots)
print(f"   ✓ {n} COCO images moved")


# ─────────────────────────────────────────────────────────────────────────────
# Open Images — Mountain, Road
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/2] Moving Open Images (Mountain, Road)...")
oi_img_roots = [
    FIFTYONE_DIR / "open-images-v7" / "train" / "data",
    FIFTYONE_DIR / "open-images-v7" / "train",
    FIFTYONE_DIR / "open-images-v7",
]
oi_lbl_roots = [
    FIFTYONE_DIR / "open-images-v7" / "train" / "labels",
    FIFTYONE_DIR / "open-images-v7" / "labels",
]
n = move_from_source("oi", oi_img_roots, oi_lbl_roots)
print(f"   ✓ {n} Open Images images moved")


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
train_imgs = list((DATASET_DIR / "images" / "train").glob("*"))
val_imgs   = list((DATASET_DIR / "images" / "val").glob("*"))
train_lbls = list((DATASET_DIR / "labels" / "train").glob("*.txt"))
val_lbls   = list((DATASET_DIR / "labels" / "val").glob("*.txt"))

print(f"""
══════════════════════════════════════════
  Dataset ready at: {DATASET_DIR}
──────────────────────────────────────────
  Train images : {len(train_imgs)}
  Train labels : {len(train_lbls)}
  Val   images : {len(val_imgs)}
  Val   labels : {len(val_lbls)}
══════════════════════════════════════════

Next → python scripts/1_download_dataset.py
       (only if you need more data)
  OR → python scripts/2_setup.py
       (if images are enough, go straight to setup)
""")


# ─────────────────────────────────────────────────────────────────────────────
# Debug — print C drive folder structure if nothing was found
# ─────────────────────────────────────────────────────────────────────────────
if len(train_imgs) == 0 and len(val_imgs) == 0:
    print("⚠ No images were moved! Printing C drive FiftyOne structure...\n")
    for p in sorted(FIFTYONE_DIR.rglob("*")):
        # Only print directories and image files
        if p.is_dir() or p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            print(f"  {p}")
        if sum(1 for _ in FIFTYONE_DIR.rglob("*.jpg")) > 20:
            print("  ... (truncated)")
            break