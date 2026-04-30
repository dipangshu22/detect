"""
STEP 5 — Evaluate Model Accuracy
Run: python scripts/5_evaluate.py
"""

from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = Path(r"D:\ml projects\car_bike_mountain_road_detection\detector_project")
MODEL_PATH  = PROJECT_DIR / "runs" / "car_bike_detector" / "weights" / "best.pt"
YAML_PATH   = PROJECT_DIR / "dataset" / "data.yaml"
CLASS_NAMES = ["car", "bicycle", "motorcycle"]


if __name__ == "__main__":
    print("── Loading model ────────────────────────────────")
    model = YOLO(str(MODEL_PATH))

    print("── Running evaluation on val set ────────────────")
    metrics = model.val(
        data     = str(YAML_PATH),
        imgsz    = 640,
        conf     = 0.25,
        iou      = 0.45,
        device   = "0",
        workers  = 0,
        plots    = True,       # saves confusion matrix + curves
        save_json= True,       # saves detailed results
    )

    # ── Overall metrics ───────────────────────────────────────────────────────
    print(f"""
══════════════════════════════════════════════════
  OVERALL ACCURACY
──────────────────────────────────────────────────
  mAP50        : {metrics.box.map50:.3f}  (main metric — higher is better)
  mAP50-95     : {metrics.box.map:.3f}  (strict metric)
  Precision    : {metrics.box.mp:.3f}  (how correct detections are)
  Recall       : {metrics.box.mr:.3f}  (how many objects found)
══════════════════════════════════════════════════""")

    # ── What these mean ───────────────────────────────────────────────────────
    map50 = metrics.box.map50
    if map50 >= 0.7:
        grade = "🟢 GOOD — production ready"
    elif map50 >= 0.5:
        grade = "🟡 OK — works but needs more data"
    elif map50 >= 0.3:
        grade = "🟠 WEAK — needs more training data"
    else:
        grade = "🔴 POOR — something is wrong"

    print(f"  Grade : {grade}")

    # ── Per class accuracy ────────────────────────────────────────────────────
    print(f"""
── Per Class Accuracy ───────────────────────────""")
    try:
        for i, name in enumerate(CLASS_NAMES):
            ap50 = metrics.box.ap50[i]
            ap   = metrics.box.ap[i]
            bar  = "█" * int(ap50 * 20) + "░" * (20 - int(ap50 * 20))
            print(f"  {name:12} │{bar}│ AP50: {ap50:.3f}  AP: {ap:.3f}")
    except Exception as e:
        print(f"  Could not get per-class metrics: {e}")

    # ── Precision / Recall breakdown ──────────────────────────────────────────
    print(f"""
── What Each Metric Means ───────────────────────
  Precision {metrics.box.mp:.3f} → Of all detections made,
               {metrics.box.mp*100:.1f}% were actually correct

  Recall    {metrics.box.mr:.3f} → Of all real objects in images,
               {metrics.box.mr*100:.1f}% were detected

  mAP50     {metrics.box.map50:.3f} → Overall score (main benchmark)
               Target: >0.5 for decent model
                       >0.7 for good model
                       >0.9 for excellent model

── Saved Files ──────────────────────────────────
  confusion_matrix.png  → which classes get confused
  PR_curve.png          → precision vs recall tradeoff
  F1_curve.png          → best confidence threshold
  results.png           → loss + mAP over epochs
""")

    # ── Advice ────────────────────────────────────────────────────────────────
    print("── How to Improve Accuracy ──────────────────────")
    if metrics.box.map50 < 0.5:
        print("  1. Add more training images (aim for 1000+)")
        print("  2. Train for more epochs (try 100)")
        print("  3. Use larger model: yolov8s.pt instead of yolov8n.pt")
    if metrics.box.mr < 0.5:
        print("  4. Low recall — lower conf threshold to 0.15")
    if metrics.box.mp < 0.6:
        print("  5. Low precision — raise conf threshold to 0.35")
    print()