"""
EMERGENCY FIX — Direct Copy from C to D
Skips FiftyOne entirely. Just copies what's already downloaded.

Run: python scripts/1_download_dataset.py
"""

import json, shutil, random
from pathlib import Path

SEED = 42
random.seed(SEED)
VAL_SPLIT = 0.2

DATASET_DIR  = Path(r"D:\ml projects\car_bike_mountain_road_detection\detector_project\dataset")
FIFTYONE_DIR = Path(r"C:\Users\91700\fiftyone")

CLASS_NAMES  = ["car", "bicycle", "motorcycle"]
CLASS_MAP    = {name: idx for idx, name in enumerate(CLASS_NAMES)}
COCO_CAT_IDS = {"car": 3, "motorcycle": 4, "bicycle": 2}

for split in ["train", "val"]:
    (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

print(f"✓ Folders ready at {DATASET_DIR}\n")


# ── Step 1: Scan C drive and show what's available ───────────────────────────
coco_img_dir = FIFTYONE_DIR / "coco-2017" / "train" / "data"
coco_ann     = FIFTYONE_DIR / "coco-2017" / "raw" / "instances_train2017.json"
oi_img_dir   = FIFTYONE_DIR / "open-images-v7" / "train" / "data"

print("── Scanning C drive ─────────────────────────────")
print(f"  COCO images     : {'✅ ' + str(len(list(coco_img_dir.glob('*.jpg')))) + ' images' if coco_img_dir.exists() else '❌ Not found'}")
print(f"  COCO annotation : {'✅ Found' if coco_ann.exists() else '❌ Not found'}")
print(f"  Open Images     : {'✅ ' + str(len(list(oi_img_dir.glob('*.jpg')))) + ' images' if oi_img_dir.exists() else '❌ Not found'}")
print("─────────────────────────────────────────────────\n")


# ── Step 2: Copy COCO with YOLO labels ───────────────────────────────────────
print("[1/2] Copying COCO images + converting labels ...")

if not coco_img_dir.exists() or not coco_ann.exists():
    print("   ❌ COCO files missing on C drive. Skipping.")
    n_coco = 0
else:
    with open(coco_ann, "r") as f:
        coco_data = json.load(f)

    wanted_cat_ids   = set(COCO_CAT_IDS.values())
    catid_to_yoloid  = {v: CLASS_MAP[k] for k, v in COCO_CAT_IDS.items()}
    imgid_to_info    = {img["id"]: img for img in coco_data["images"]}

    imgid_to_anns = {}
    for ann in coco_data["annotations"]:
        if ann["category_id"] in wanted_cat_ids:
            imgid_to_anns.setdefault(ann["image_id"], []).append(ann)

    all_imgids = list(imgid_to_anns.keys())
    random.shuffle(all_imgids)
    selected = all_imgids[:500]

    n_coco = 0
    for img_id in selected:
        info     = imgid_to_info.get(img_id)
        if not info:
            continue
        img_file = coco_img_dir / info["file_name"]
        if not img_file.exists():
            continue

        split    = "val" if random.random() < VAL_SPLIT else "train"
        shutil.copy2(img_file, DATASET_DIR / "images" / split / img_file.name)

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
            lines.append(f"{yolo_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        lbl_path = DATASET_DIR / "labels" / split / (img_file.stem + ".txt")
        lbl_path.write_text("\n".join(lines))
        n_coco += 1

    print(f"   ✓ {n_coco} COCO images copied with YOLO labels")


# ── Step 3: Copy Open Images ─────────────────────────────────────────────────
print("\n[2/2] Copying Open Images ...")

if not oi_img_dir.exists():
    print("   ❌ Open Images folder missing. Skipping.")
    n_oi = 0
else:
    all_imgs = list(oi_img_dir.glob("*.jpg")) + list(oi_img_dir.glob("*.png"))
    random.shuffle(all_imgs)
    selected_oi = all_imgs[:300]

    n_oi = 0
    for img_file in selected_oi:
        split    = "val" if random.random() < VAL_SPLIT else "train"
        dest_img = DATASET_DIR / "images" / split / img_file.name
        shutil.copy2(img_file, dest_img)
        # Empty label = background/scene image
        (DATASET_DIR / "labels" / split / (img_file.stem + ".txt")).touch()
        n_oi += 1

    print(f"   ✓ {n_oi} Open Images copied")


# ── Step 4: Write data.yaml ───────────────────────────────────────────────────
yaml_path = DATASET_DIR / "data.yaml"
yaml_path.write_text(
f"""path: {str(DATASET_DIR).replace(chr(92), '/')}
train: images/train
val: images/val
nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
)
print(f"\n✓ data.yaml written")


# ── Summary ───────────────────────────────────────────────────────────────────
train_imgs = len(list((DATASET_DIR / "images" / "train").glob("*")))
val_imgs   = len(list((DATASET_DIR / "images" / "val").glob("*")))
train_lbls = len(list((DATASET_DIR / "labels" / "train").glob("*.txt")))
val_lbls   = len(list((DATASET_DIR / "labels" / "val").glob("*.txt")))

print(f"""
══════════════════════════════════════════════
  Dataset ready at: {DATASET_DIR}
──────────────────────────────────────────────
  Train : {train_imgs} images  |  {train_lbls} labels
  Val   : {val_imgs} images  |  {val_lbls} labels
══════════════════════════════════════════════
Next → python scripts/2_setup.py
""")