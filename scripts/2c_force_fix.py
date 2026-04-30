"""
STEP 2c — Force Fix Labels (ignores early exit)
Run: python scripts/2c_force_fix.py
"""

import json, shutil, random
from pathlib import Path

SEED = 42
random.seed(SEED)
VAL_SPLIT    = 0.2

DATASET_DIR  = Path(r"D:\ml projects\car_bike_mountain_road_detection\detector_project\dataset")
FIFTYONE_DIR = Path(r"C:\Users\91700\fiftyone")
COCO_IMG_DIR = FIFTYONE_DIR / "coco-2017" / "train" / "data"
COCO_ANN     = FIFTYONE_DIR / "coco-2017" / "raw" / "instances_train2017.json"

CLASS_NAMES  = ["car", "bicycle", "motorcycle"]
CLASS_MAP    = {name: idx for idx, name in enumerate(CLASS_NAMES)}
COCO_CAT_IDS = {"car": 3, "motorcycle": 4, "bicycle": 2}

wanted_cat_ids  = set(COCO_CAT_IDS.values())
catid_to_yoloid = {v: CLASS_MAP[k] for k, v in COCO_CAT_IDS.items()}


# ── Current state ─────────────────────────────────────────────────────────────
print("── Current dataset state ────────────────────────")
for split in ["train", "val"]:
    lbls   = list((DATASET_DIR / "labels" / split).glob("*.txt"))
    empty  = sum(1 for l in lbls if l.stat().st_size == 0)
    filled = len(lbls) - empty
    print(f"  {split:5} → {len(lbls)} labels  ({filled} with boxes | {empty} empty)")


# ── Load COCO annotations ─────────────────────────────────────────────────────
print("\n── Loading COCO annotations ─────────────────────")
if not COCO_ANN.exists():
    print(f"  ❌ Not found: {COCO_ANN}")
    exit()
if not COCO_IMG_DIR.exists():
    print(f"  ❌ Not found: {COCO_IMG_DIR}")
    exit()

with open(COCO_ANN, "r") as f:
    coco_data = json.load(f)

imgid_to_info = {img["id"]: img for img in coco_data["images"]}

imgid_to_anns = {}
for ann in coco_data["annotations"]:
    if ann["category_id"] in wanted_cat_ids:
        imgid_to_anns.setdefault(ann["image_id"], []).append(ann)

# Only use images physically present in cache
available = [
    img_id for img_id, info in imgid_to_info.items()
    if img_id in imgid_to_anns
    and (COCO_IMG_DIR / info["file_name"]).exists()
]

print(f"  COCO images available in cache : {len(list(COCO_IMG_DIR.glob('*.jpg')))}")
print(f"  Images with wanted classes     : {len(available)}")

if len(available) == 0:
    print("\n  ❌ No matching images found in COCO cache!")
    print("  Check your COCO category IDs. Printing first 5 categories:")
    for cat in coco_data["categories"][:10]:
        print(f"    id={cat['id']}  name={cat['name']}")
    exit()


# ── Clear old empty labels & copy COCO properly ───────────────────────────────
print("\n── Clearing empty labels and copying COCO ───────")

# Remove ALL existing empty label files to start clean
cleared = 0
for split in ["train", "val"]:
    for lbl in (DATASET_DIR / "labels" / split).glob("*.txt"):
        if lbl.stat().st_size == 0:
            # Also remove matching image (it's a background OI image, not useful yet)
            img = DATASET_DIR / "images" / split / (lbl.stem + ".jpg")
            if img.exists():
                img.unlink()
            lbl.unlink()
            cleared += 1

print(f"  Cleared {cleared} empty label + image pairs")

# Copy COCO images + write YOLO labels
random.seed(SEED)
random.shuffle(available)
selected = available[:500]

copied = 0
skipped = 0
for img_id in selected:
    info     = imgid_to_info[img_id]
    img_file = COCO_IMG_DIR / info["file_name"]
    if not img_file.exists():
        skipped += 1
        continue

    split    = "val" if random.random() < VAL_SPLIT else "train"
    dest_img = DATASET_DIR / "images" / split / img_file.name
    shutil.copy2(img_file, dest_img)

    # Convert COCO bbox → YOLO format
    W, H  = info["width"], info["height"]
    lines = []
    for ann in imgid_to_anns[img_id]:
        if ann["category_id"] not in wanted_cat_ids:
            continue
        yolo_id    = catid_to_yoloid[ann["category_id"]]
        x, y, w, h = ann["bbox"]
        cx = max(0.0, min(1.0, (x + w / 2) / W))
        cy = max(0.0, min(1.0, (y + h / 2) / H))
        nw = max(0.0, min(1.0, w / W))
        nh = max(0.0, min(1.0, h / H))
        lines.append(f"{yolo_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    lbl_path = DATASET_DIR / "labels" / split / (img_file.stem + ".txt")
    lbl_path.write_text("\n".join(lines))
    copied += 1

print(f"  ✓ Copied  : {copied} COCO images with YOLO labels")
print(f"  ✗ Skipped : {skipped} (not in cache)")


# ── Final summary ─────────────────────────────────────────────────────────────
print("\n── Final Dataset State ──────────────────────────")
for split in ["train", "val"]:
    imgs   = list((DATASET_DIR / "images" / split).glob("*"))
    lbls   = list((DATASET_DIR / "labels" / split).glob("*.txt"))
    empty  = sum(1 for l in lbls if l.stat().st_size == 0)
    filled = len(lbls) - empty
    print(f"  {split:5} → {len(imgs)} images | {filled} labeled | {empty} background")

# Sample check
print("\n── Sampling 3 label files ───────────────────────")
all_filled = [l for split in ["train","val"]
              for l in (DATASET_DIR / "labels" / split).glob("*.txt")
              if l.stat().st_size > 0]
for lbl in random.sample(all_filled, min(3, len(all_filled))):
    lines = lbl.read_text().strip().splitlines()
    print(f"  📄 {lbl.name} → {len(lines)} boxes")
    for line in lines[:2]:
        parts  = line.split()
        cls_id = int(parts[0])
        print(f"       class={CLASS_NAMES[cls_id]}  cx={parts[1]}  cy={parts[2]}")

print("""
══════════════════════════════════════════════
Next → python scripts/3_train.py
""")