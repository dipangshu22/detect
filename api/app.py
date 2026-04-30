"""
Render Deployment — Flask API
Exposes your trained model as a REST API.

Endpoints:
  GET  /           → health check + class list
  POST /detect     → upload image, get detections back as JSON
  GET  /detect/url → detect from an image URL (optional)
"""

import os, tempfile, requests
from pathlib import Path
from flask import Flask, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# Load model once at startup
MODEL_PATH = Path(__file__).parent / "best.pt"
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "best.pt not found. Copy your trained model here before deploying."
    )

print(f"Loading model from {MODEL_PATH}...")
model = YOLO(str(MODEL_PATH))
CLASSES = ["mountain", "bike", "car", "road"]
print("Model ready.")


def run_inference(image_path: str, conf: float = 0.40):
    results = model.predict(image_path, conf=conf, device="cpu", verbose=False)
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "class":      CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id),
            "confidence": round(float(box.conf[0]), 3),
            "box": {
                "x1": int(box.xyxy[0][0]),
                "y1": int(box.xyxy[0][1]),
                "x2": int(box.xyxy[0][2]),
                "y2": int(box.xyxy[0][3]),
            },
        })
    return detections


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def health():
    return jsonify({
        "status":  "running",
        "model":   "YOLOv8n custom",
        "classes": CLASSES,
        "endpoints": {
            "POST /detect":     "Upload image file",
            "GET  /detect/url": "Detect from image URL (?url=...&conf=0.4)",
        }
    })


@app.route("/detect", methods=["POST"])
def detect_file():
    if "image" not in request.files:
        return jsonify({"error": "No image file. Send as multipart/form-data with key 'image'"}), 400

    conf = float(request.args.get("conf", 0.40))
    file = request.files["image"]

    suffix = Path(file.filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
        try:
            detections = run_inference(tmp.name, conf)
        finally:
            os.unlink(tmp.name)

    return jsonify({
        "detections": detections,
        "count":      len(detections),
        "conf_threshold": conf,
    })


@app.route("/detect/url", methods=["GET"])
def detect_url():
    img_url = request.args.get("url")
    if not img_url:
        return jsonify({"error": "Provide ?url=https://..."}), 400

    conf = float(request.args.get("conf", 0.40))
    try:
        resp = requests.get(img_url, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        return jsonify({"error": f"Could not fetch image: {e}"}), 400

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(resp.content)
        try:
            detections = run_inference(tmp.name, conf)
        finally:
            os.unlink(tmp.name)

    return jsonify({
        "source":     img_url,
        "detections": detections,
        "count":      len(detections),
        "conf_threshold": conf,
    })


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
