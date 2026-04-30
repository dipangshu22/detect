# Mountain · Bike · Car · Road — Object Detector

Custom YOLOv8 Nano detector trained on 4 classes, deployable as a REST API on Render.
[![Demo](https://img.shields.io/badge/demo-live-brightgreen)](https://ui-for-detect.vercel.app/)

## Folder structure

```
detector_project/
├── scripts/
│   ├── 1_download_dataset.py   ← pull images from COCO + Open Images
│   ├── 2_setup.py              ← validate dataset + write data.yaml
│   ├── 3_train.py              ← train YOLOv8n on CPU
│   ├── 4_evaluate.py           ← print per-class metrics
│   └── 5_predict.py            ← run detection on your images
├── api/
│   ├── app.py                  ← Flask REST API
│   ├── best.pt                 ← (copy here after training)
│   └── requirements.txt        ← Render dependencies
├── dataset/                    ← auto-created by step 1
├── runs/                       ← auto-created by training
├── best.pt                     ← auto-copied after training
├── data.yaml                   ← auto-created by step 2
├── requirements.txt            ← training dependencies
└── render.yaml                 ← Render deploy config
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dataset (~10–30 min)
```bash
python scripts/1_download_dataset.py
```

### 3. Set up config
```bash
python scripts/2_setup.py
```

### 4. Train model (~2–5 hrs on CPU)
```bash
python scripts/3_train.py
```

### 5. Evaluate
```bash
python scripts/4_evaluate.py
```

### 6. Run detection on your images
```bash
python scripts/5_predict.py --source test_images/
python scripts/5_predict.py --source photo.jpg --conf 0.5
```

---

## Deploy to Render

1. Copy `best.pt` → `api/best.pt`
2. Push this folder to GitHub
3. Go to render.com → New Web Service → connect repo
4. Render auto-reads `render.yaml` and deploys

### API endpoints

| Method | Endpoint       | Description                        |
|--------|----------------|------------------------------------|
| GET    | `/`            | Health check + class list          |
| POST   | `/detect`      | Upload image file, get detections  |
| GET    | `/detect/url`  | Detect from image URL              |

### Example request
```bash
curl -X POST https://your-app.onrender.com/detect \
  -F "image=@photo.jpg"
```

### Example response
```json
{
  "detections": [
    {"class": "car",  "confidence": 0.87, "box": {"x1":120,"y1":45,"x2":380,"y2":210}},
    {"class": "road", "confidence": 0.91, "box": {"x1":0,  "y1":300,"x2":640,"y2":480}}
  ],
  "count": 2,
  "conf_threshold": 0.4
}
```

## Classes

| ID | Class    | Source        |
|----|----------|---------------|
| 0  | mountain | Open Images   |
| 1  | bike     | COCO          |
| 2  | car      | COCO          |
| 3  | road     | Open Images   |
