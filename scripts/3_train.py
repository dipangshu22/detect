"""
STEP 3 — Train YOLOv8 Model (GPU + Windows Fixed)
Run: python scripts/3_train.py
"""

import subprocess, sys
from pathlib import Path


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Installing ultralytics...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
        from ultralytics import YOLO

    import torch

    PROJECT_DIR = Path(r"D:\ml projects\car_bike_mountain_road_detection\detector_project")
    DATASET_DIR = PROJECT_DIR / "dataset"
    RUNS_DIR    = PROJECT_DIR / "runs"
    YAML_PATH   = DATASET_DIR / "data.yaml"

    # ── GPU Check ─────────────────────────────────────────────────────────────
    print("── GPU Check ────────────────────────────────────")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  ✅ GPU  : {gpu_name}")
        print(f"  ✅ VRAM : {gpu_mem:.1f} GB")
        DEVICE = "0"
        BATCH  = 8    # safe for GTX 1650 4GB
    else:
        print("  ⚠ No GPU — running on CPU")
        DEVICE = "cpu"
        BATCH  = 4

    # ── Dataset Check ─────────────────────────────────────────────────────────
    print("\n── Dataset Check ────────────────────────────────")
    if not YAML_PATH.exists():
        print(f"  ❌ data.yaml not found: {YAML_PATH}")
        return

    train_imgs = list((DATASET_DIR / "images" / "train").glob("*"))
    val_imgs   = list((DATASET_DIR / "images" / "val").glob("*"))
    print(f"  ✅ data.yaml found")
    print(f"  Train : {len(train_imgs)} images")
    print(f"  Val   : {len(val_imgs)} images")

    if len(train_imgs) == 0:
        print("  ❌ No training images found!")
        return

    # ── Train ─────────────────────────────────────────────────────────────────
    print(f"\n── Starting Training ────────────────────────────")
    print(f"  Model  : YOLOv8n")
    print(f"  Epochs : 50")
    print(f"  Batch  : {BATCH}")
    print(f"  Device : {DEVICE}")
    print("─────────────────────────────────────────────────\n")

    model = YOLO("yolov8n.pt")

    try:
        results = model.train(
            data      = str(YAML_PATH),
            epochs    = 50,
            imgsz     = 640,
            batch     = BATCH,
            project   = str(RUNS_DIR),
            name      = "car_bike_detector",
            exist_ok  = True,
            device    = DEVICE,
            workers   = 0,        # ← fixes Windows multiprocessing issue
            amp       = False,    # ← fixes GTX 1650 AMP/NaN warning

            # Augmentation
            hsv_h     = 0.015,
            hsv_s     = 0.7,
            hsv_v     = 0.4,
            flipud    = 0.0,
            fliplr    = 0.5,
            mosaic    = 1.0,
            mixup     = 0.1,
            scale     = 0.5,
            translate = 0.1,

            patience  = 20,
            verbose   = True,
            plots     = True,
            save      = True,
            val       = True,
        )

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\n  ❌ Out of memory — retrying with batch=4 ...")
            import torch
            torch.cuda.empty_cache()
            results = model.train(
                data     = str(YAML_PATH),
                epochs   = 50,
                imgsz    = 640,
                batch    = 4,
                project  = str(RUNS_DIR),
                name     = "car_bike_detector",
                exist_ok = True,
                device   = DEVICE,
                workers  = 0,
                amp      = False,
                patience = 20,
                verbose  = True,
                plots    = True,
            )
        else:
            raise e

    # ── Validate ──────────────────────────────────────────────────────────────
    print("\n── Validation Results ───────────────────────────")
    metrics = model.val()
    print(f"  mAP50     : {metrics.box.map50:.3f}")
    print(f"  mAP50-95  : {metrics.box.map:.3f}")
    print(f"  Precision : {metrics.box.mp:.3f}")
    print(f"  Recall    : {metrics.box.mr:.3f}")

    # ── Per class ─────────────────────────────────────────────────────────────
    CLASS_NAMES = ["car", "bicycle", "motorcycle"]
    print("\n── Per Class AP50 ───────────────────────────────")
    try:
        for i, name in enumerate(CLASS_NAMES):
            ap = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0.0
            print(f"  {name:12} → {ap:.3f}")
    except Exception:
        pass

    best_model = RUNS_DIR / "car_bike_detector" / "weights" / "best.pt"
    print(f"""
══════════════════════════════════════════════════
  ✅ Training Complete!
──────────────────────────────────────────────────
  Best model : {best_model}
  Plots      : {RUNS_DIR / 'car_bike_detector'}
══════════════════════════════════════════════════
Next → python scripts/4_detect.py
""")


# ── Windows multiprocessing fix ───────────────────────────────────────────────
if __name__ == '__main__':
    main()