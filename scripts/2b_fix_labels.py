"""
STEP 2b — Diagnose + Fix Empty Labels
Run: python scripts/2b_fix_labels.py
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


# ── Diagnose ──────────────────────────────────────────────────────────────────
print("── Diagnosing current dataset ───────────────────")

all_lbls   = list((DATASET_DIR / "labels" / "train").glob("*.txt"))
empty_lbls = [l for l in all_lbls if l.stat().st_size == 0]
filled_lbls = [l for l in all_lbls if l.stat().st_size > 0]

print(f"  Total label files  : {len(all_lbls)}")
print(f"  Empty  (no boxes)  : {len(empty_lbls)}")
print(f"  Filled (has boxes) : {len(filled_lbls)}")

if len(filled_lbls) == 0:
    print("\n  ❌ No labels have bounding boxes!")
    print("     COCO images were NOT copied correctly.")
    print("     Fixing now...\n")
else:
    print(f"\n  ✅ {len(filled_lbls)} labels already have boxes. Nothing to fix.")
    exit()


# ── Check COCO cache ──────────────────────────────────────────────────────────
print("── Checking COCO cache on C drive ───────────────")
coco_imgs = list(COCO_IMG_DIR.glob("*.jpg")) if COCO_IMG_DIR.exists() else []
print(f"  COCO image dir  : {'✅ ' + str(len(coco_imgs)) + ' images' if coco_imgs else '❌ NOT FOUND'}")
print(f"  COCO annotation : {'✅ Found' if COCO_ANN.exists() else '❌ NOT FOUND'}")

if not COCO_IMG_DIR.exists() or not COCO_ANN.exists():
    print("""
  ❌ COCO cache missing. Re-download with:

      python -c "
import fiftyone.zoo as foz
foz.load_zoo_dataset('coco-2017', split='train',
    label_types=['detections'],
    classes=['car','bicycle','motorcycle'],
    max_samples=500)
"
""")
    exit()


# ── Fix: Copy COCO images + write YOLO labels ─────────────────────────────────
print("\n── Copying COCO images + writing YOLO labels ────")

with open(COCO_ANN, "r") as f:
    coco_data = json.load(f)

imgid_to_info = {img["id"]: img for img in coco_data["images"]}

imgid_to_anns = {}
for ann in coco_data["annotations"]:
    if ann["category_id"] in wanted_cat_ids:
        imgid_to_anns.setdefault(ann["image_id"], []).append(ann)

# Only pick images that are actually in the COCO cache
available = [
    img_id for img_id, info in imgid_to_info.items()
    if img_id in imgid_to_anns
    and (COCO_IMG_DIR / info["file_name"]).exists()
]

random.seed(SEED)
random.shuffle(available)
selected = available[:500]
print(f"  Found {len(available)} usable COCO images, copying {len(selected)} ...")

copied = 0
for img_id in selected:
    info     = imgid_to_info[img_id]
    img_file = COCO_IMG_DIR / info["file_name"]
    split    = "val" if random.random() < VAL_SPLIT else "train"

    # Copy image
    dest_img = DATASET_DIR / "images" / split / img_file.name
    shutil.copy2(img_file, dest_img)

    # Write YOLO label
    W, H  = info["width"], info["height"]
    lines = []
    for ann in imgid_to_anns[img_id]:
        if ann["category_id"] not in wanted_cat_ids:
            continue
        yolo_id    = catid_to_yoloid[ann["category_id"]]
        x, y, w, h = ann["bbox"]
        cx = (x + w / 2) / W
        cy = (y + h / 2) / H
        nw, nh = w / W, h / H
        # Clamp to [0, 1] to avoid invalid boxes
        cx, cy, nw, nh = (
            max(0.0, min(1.0, cx)),
            max(0.0, min(1.0, cy)),
            max(0.0, min(1.0, nw)),
            max(0.0, min(1.0, nh)),
        )
        lines.append(f"{yolo_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    lbl_path = DATASET_DIR / "labels" / split / (img_file.stem + ".txt")
    lbl_path.write_text("\n".join(lines))
    copied += 1

print(f"  ✓ {copied} COCO images copied with bounding box labels")


# ── Final summary ─────────────────────────────────────────────────────────────
for split in ["train", "val"]:
    imgs  = list((DATASET_DIR / "images" / split).glob("*"))
    lbls  = list((DATASET_DIR / "labels" / split).glob("*.txt"))
    empty = sum(1 for l in lbls if l.stat().st_size == 0)
    filled = len(lbls) - empty
    print(f"""
  {split.upper()}
    Images  : {len(imgs)}
    Labels  : {len(lbls)}  ({filled} with boxes  |  {empty} background)""")

print("""
══════════════════════════════════════════════
  ✅ Fix complete — ready to train!
══════════════════════════════════════════════
Next → python scripts/3_train.py
""")