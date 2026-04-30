"""
STEP 4 — Run Detection on Images / Video / Webcam
Run: python scripts/4_detect.py

Modes:
  image   → detect on a single image or folder
  video   → detect on a video file
  webcam  → detect live from webcam
"""

from pathlib import Path
from ultralytics import YOLO
import cv2, sys


# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(r"D:\ml projects\car_bike_mountain_road_detection\detector_project")
MODEL_PATH  = PROJECT_DIR / "runs" / "car_bike_detector" / "weights" / "best.pt"
OUTPUT_DIR  = PROJECT_DIR / "detections"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["car", "bicycle", "motorcycle"]
CONF        = 0.25    # confidence threshold (lower = more detections)
IOU         = 0.45    # NMS IoU threshold


# ── Load model ────────────────────────────────────────────────────────────────
def load_model():
    if not MODEL_PATH.exists():
        print(f"❌ Model not found: {MODEL_PATH}")
        print("   Run: python scripts/3_train.py first")
        sys.exit()
    print(f"✅ Loading model: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


# ── Detect on image or folder ─────────────────────────────────────────────────
def detect_images(model, source: str):
    source = Path(source)
    if not source.exists():
        print(f"❌ Source not found: {source}")
        return

    # Collect images
    if source.is_dir():
        images = (list(source.glob("*.jpg")) +
                  list(source.glob("*.jpeg")) +
                  list(source.glob("*.png")))
        print(f"📂 Found {len(images)} images in {source}")
    else:
        images = [source]
        print(f"🖼  Detecting on: {source}")

    if not images:
        print("❌ No images found!")
        return

    results = model.predict(
        source     = [str(i) for i in images],
        conf       = CONF,
        iou        = IOU,
        save       = True,
        project    = str(OUTPUT_DIR),
        name       = "images",
        exist_ok   = True,
        line_width = 2,
    )

    # Print summary
    print(f"\n── Detection Results ────────────────────────────")
    total_boxes = 0
    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            continue
        img_name = Path(r.path).name
        counts   = {}
        for cls_id in boxes.cls.tolist():
            name = CLASS_NAMES[int(cls_id)]
            counts[name] = counts.get(name, 0) + 1
        total_boxes += len(boxes)
        summary = "  |  ".join([f"{k}: {v}" for k, v in counts.items()])
        print(f"  📄 {img_name:30} → {summary}")

    print(f"\n  Total detections : {total_boxes}")
    print(f"  Saved to         : {OUTPUT_DIR / 'images'}")


# ── Detect on video ───────────────────────────────────────────────────────────
def detect_video(model, source: str):
    source = Path(source)
    if not source.exists():
        print(f"❌ Video not found: {source}")
        return

    print(f"🎬 Detecting on video: {source}")
    results = model.predict(
        source     = str(source),
        conf       = CONF,
        iou        = IOU,
        save       = True,
        project    = str(OUTPUT_DIR),
        name       = "video",
        exist_ok   = True,
        line_width = 2,
        stream     = True,   # memory efficient for long videos
    )

    frame_count = 0
    for r in results:
        frame_count += 1
        if frame_count % 30 == 0:   # print every 30 frames
            n = len(r.boxes) if r.boxes else 0
            print(f"  Frame {frame_count:5d} → {n} detections")

    print(f"\n  Processed {frame_count} frames")
    print(f"  Saved to  : {OUTPUT_DIR / 'video'}")


# ── Detect on webcam ──────────────────────────────────────────────────────────
def detect_webcam(model):
    print("📷 Starting webcam detection — press Q to quit")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(
            source     = frame,
            conf       = CONF,
            iou        = IOU,
            verbose    = False,
        )

        # Draw boxes manually
        annotated = results[0].plot()

        # Show FPS + detection count
        n = len(results[0].boxes) if results[0].boxes else 0
        cv2.putText(annotated, f"Detections: {n}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Detection — press Q to quit", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Webcam closed")


# ── Test on validation images ─────────────────────────────────────────────────
def detect_val_samples(model, n=10):
    val_dir = PROJECT_DIR / "dataset" / "images" / "val"
    images  = list(val_dir.glob("*.jpg"))[:n]

    if not images:
        print("❌ No val images found")
        return

    print(f"🔍 Running on {len(images)} validation samples...")
    detect_images(model, str(val_dir))


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = load_model()

    print("""
── Choose Detection Mode ─────────────────────────
  1 → Test on validation images (quick check)
  2 → Detect on image or folder
  3 → Detect on video file
  4 → Live webcam detection
─────────────────────────────────────────────────""")

    choice = input("Enter choice (1/2/3/4): ").strip()

    if choice == "1":
        detect_val_samples(model, n=20)

    elif choice == "2":
        path = input("Enter image path or folder: ").strip().strip('"')
        detect_images(model, path)

    elif choice == "3":
        path = input("Enter video path: ").strip().strip('"')
        detect_video(model, path)

    elif choice == "4":
        detect_webcam(model)

    else:
        print("Invalid choice — running on val images by default")
        detect_val_samples(model, n=20)

    print(f"\n✅ Done! Results saved to: {OUTPUT_DIR}")