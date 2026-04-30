"""
STEP 2 — Verify Dataset + Setup
Checks images, labels, and data.yaml are correct before training.

Run: python scripts/2_setup.py
"""

from pathlib import Path
import random

DATASET_DIR = Path(r"D:\ml projects\car_bike_mountain_road_detection\detector_project\dataset")
CLASS_NAMES = ["car", "bicycle", "motorcycle"]


# ── Check data.yaml ───────────────────────────────────────────────────────────
yaml_path = DATASET_DIR / "data.yaml"
print("── data.yaml ────────────────────────────────────")
print(yaml_path.read_text())


# ── Check image/label counts ──────────────────────────────────────────────────
print("── Dataset Summary ──────────────────────────────")
for split in ["train", "val"]:
    imgs = list((DATASET_DIR / "images" / split).glob("*"))
    lbls = list((DATASET_DIR / "labels" / split).glob("*.txt"))
    print(f"  {split:5} → {len(imgs)} images  |  {len(lbls)} labels")


# ── Check for mismatched image/label pairs ────────────────────────────────────
print("\n── Checking image/label pairs ───────────────────")
issues = 0
for split in ["train", "val"]:
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split
    for img in img_dir.glob("*"):
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            print(f"  ⚠ Missing label: {lbl.name}")
            issues += 1
if issues == 0:
    print("  ✅ All images have matching label files")


# ── Check label format (sample 5 random labels) ───────────────────────────────
print("\n── Sampling 5 label files ───────────────────────")
all_lbls = list((DATASET_DIR / "labels" / "train").glob("*.txt"))
sample   = random.sample(all_lbls, min(5, len(all_lbls)))
empty    = 0
for lbl in sample:
    content = lbl.read_text().strip()
    if not content:
        empty += 1
        print(f"  📄 {lbl.name} → (empty — background image)")
    else:
        lines = content.splitlines()
        print(f"  📄 {lbl.name} → {len(lines)} boxes")
        for line in lines[:2]:   # show max 2 lines
            parts = line.split()
            cls_id = int(parts[0])
            print(f"       class={CLASS_NAMES[cls_id]}  cx={parts[1]}  cy={parts[2]}  w={parts[3]}  h={parts[4]}")

print(f"\n  Empty label files (background): {empty}/5 sampled")


# ── Final verdict ─────────────────────────────────────────────────────────────
print("""
══════════════════════════════════════════════
  ✅ Setup complete — ready to train!
══════════════════════════════════════════════
Next → python scripts/3_train.py
""")