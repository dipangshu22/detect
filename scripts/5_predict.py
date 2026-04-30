"""
STEP 5 — Run Predictions
Detect mountains, bikes, cars, roads in new images.

Usage:
  python scripts/5_predict.py --source test_images/
  python scripts/5_predict.py --source photo.jpg
  python scripts/5_predict.py --source photo.jpg --conf 0.5
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

BASE    = Path(__file__).parent.parent
WEIGHTS = BASE / "best.pt"
CLASSES = ["mountain", "bike", "car", "road"]

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="test_images/", help="Image, folder, or video path")
parser.add_argument("--conf",   type=float, default=0.40, help="Confidence threshold")
parser.add_argument("--show",   action="store_true", help="Show result in a window")
args = parser.parse_args()

if not WEIGHTS.exists():
    raise FileNotFoundError(f"{WEIGHTS} not found — run scripts/3_train.py first.")

model = YOLO(str(WEIGHTS))

print(f"Model  : {WEIGHTS.name}")
print(f"Source : {args.source}")
print(f"Conf   : {args.conf}\n")

results = model.predict(
    source=args.source,
    imgsz=416,
    conf=args.conf,
    device="cpu",
    save=True,
    show=args.show,
    line_width=2,
    project=str(BASE / "runs"),
    name="predict",
    exist_ok=True,
)

print("\n" + "="*50)
for r in results:
    print(f"\nImage: {Path(r.path).name}")
    if not r.boxes or len(r.boxes) == 0:
        print("  No detections above threshold.")
        continue
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        name   = CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id)
        x1,y1,x2,y2 = [int(v) for v in box.xyxy[0]]
        print(f"  [{name:>8}]  conf={conf:.2f}  box=({x1},{y1})-({x2},{y2})")

print(f"\nSaved to: {BASE / 'runs' / 'predict'}/")
