# 🏆 Best Practices - แนวทางปฏิบัติที่ดีสำหรับ YOLO12

> เทคนิคและแนวทางที่ดีที่สุดสำหรับการใช้งาน YOLO12 อย่างมีประสิทธิภาพ

---

## 📚 สารบัญ

- [Data Preparation](#data-preparation)
- [Training](#training)
- [Model Selection](#model-selection)
- [Inference](#inference)
- [Deployment](#deployment)
- [Production](#production)

---

## Data Preparation

### 📸 การเก็บรูปภาพ

#### ✅ ทำ

```python
# 1. ใช้ resolution สูง
- ต้นฉบับ: 1920x1080 ขึ้นไป
- Training: resize เป็น 640x640

# 2. หลากหลายสภาพแวดล้อม
- แสงสว่างต่างกัน (เช้า, กลางวัน, เย็น)
- มุมมองต่างกัน (บน, ข้าง, ล่าง)
- ระยะต่างกัน (ใกล้, กลาง, ไกล)

# 3. ครอบคลุมทุกสถานการณ์
- Weather: แดด, ฝน, หมอก
- Occlusion: บดบัง, บางส่วน, เต็มตัว
- Scale: เล็ก, กลาง, ใหญ่
```

#### ❌ ไม่ทำ

```python
# ❌ ภาพเบลอ, มืดเกินไป
# ❌ ภาพซ้ำกันมาก (augmentation ได้ดีกว่า)
# ❌ Label ผิด/ไม่สมบูรณ์
# ❌ Background เดียวกันหมด
```

### 🏷️ การ Label

#### ✅ Best Practices

```python
# 1. Bounding Box ที่ดี
- ชิดวัตถุพอดี (ไม่หลวมหรือแคบเกินไป)
- ครอบคลุมทั้งวัตถุ
- ไม่รวม shadow/reflection ถ้าไม่จำเป็น

# 2. Consistency
- ใช้คนเดียวกัน label ทุกครั้ง (ถ้าเป็นไปได้)
- มี guideline ชัดเจน
- Review แบบ cross-check

# 3. Edge Cases
- Label ของที่บดบัง/ตัดขอบ
- Label ของเล็กๆ ด้วย
- มี "difficult" flag สำหรับของยาก
```

#### 🛠️ เครื่องมือแนะนำ

```bash
# 1. Roboflow (แนะนำ)
- Web-based, ใช้ง่าย
- Auto-label ด้วย AI
- Augmentation ในตัว
- Export หลาย format

# 2. LabelImg
- Open-source
- Offline
- YOLO format native

# 3. CVAT
- Powerful features
- Video annotation
- Collaborative
```

### 📊 แบ่ง Dataset

```python
# แนะนำ
train: 70-80%
val:   15-20%
test:  10-15%

# สำหรับ dataset เล็ก (< 500 ภาพ)
train: 80%
val:   20%
test:  ใช้ external test set

# สำหรับ dataset ใหญ่ (> 10,000 ภาพ)
train: 80%
val:   10%
test:  10%

# สำคัญ: แบ่งแบบ stratified (สัดส่วนแต่ละ class เท่ากัน)
from sklearn.model_selection import train_test_split

train_images, val_images = train_test_split(
    all_images,
    test_size=0.2,
    stratify=labels,  # แบ่งตาม class
    random_state=42
)
```

---

## Training

### 🎯 เลือกกลยุทธ์

```python
# 1. มีข้อมูลน้อย (< 500 ภาพ)
✅ Transfer Learning
✅ Heavy Augmentation
✅ Small Model (yolo12n/s)
✅ More Epochs (100-200)

model = YOLO('yolo12s.pt')
model.train(
    data='data.yaml',
    epochs=150,
    augment=True,
    degrees=30,
    scale=0.9,
    mixup=0.2,
)

# 2. มีข้อมูลปานกลาง (500-5000 ภาพ)
✅ Fine-tuning
✅ Medium Augmentation
✅ Medium Model (yolo12m)
✅ Standard Epochs (100)

model = YOLO('yolo12m.pt')
model.train(
    data='data.yaml',
    epochs=100,
    augment=True,
)

# 3. มีข้อมูลเยอะ (> 5000 ภาพ)
✅ Full Training
✅ Light Augmentation
✅ Large Model (yolo12l/x)
✅ Many Epochs (200+)

model = YOLO('yolo12x.pt')
model.train(
    data='data.yaml',
    epochs=200,
    degrees=15,
)
```

### ⚙️ Hyperparameters

```python
# แนะนำสำหรับงานทั่วไป
model.train(
    data='data.yaml',

    # Training
    epochs=100,
    batch=16,              # ปรับตาม GPU memory
    imgsz=640,            # standard
    device=0,              # GPU 0

    # Optimizer
    optimizer='AdamW',     # ดีกว่า SGD สำหรับ attention model
    lr0=0.01,             # learning rate เริ่มต้น
    lrf=0.001,            # learning rate สุดท้าย
    momentum=0.937,
    weight_decay=0.0005,

    # Augmentation (ปรับตามข้อมูล)
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=15,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    flipud=0.0,
    mosaic=1.0,
    mixup=0.0,

    # Early Stopping
    patience=20,          # หยุดถ้า val ไม่ดีขึ้น 20 epochs

    # Logging
    save=True,
    save_period=10,       # save ทุก 10 epochs
    verbose=True,
)
```

### 📈 Monitoring

```python
# 1. ดู Training Curves
# - Loss ต้องลงทั้ง train และ val
# - Val mAP ต้องขึ้น
# - ถ้า train ลง แต่ val ไม่ลง = Overfitting

# 2. ใช้ Weights & Biases (แนะนำ)
pip install wandb

model.train(
    data='data.yaml',
    project='my-project',
    name='experiment-1'
)
# ดูได้ที่ https://wandb.ai

# 3. ใช้ TensorBoard
from torch.utils.tensorboard import SummaryWriter
tensorboard --logdir runs/train
```

### 🔄 Learning Rate Schedule

```python
# 1. Cosine Annealing (default, แนะนำ)
model.train(..., cos_lr=True)

# 2. Step Decay
model.train(..., lrf=0.01)

# 3. Warm-up
# YOLO12 มี warm-up ในตัวแล้ว (3 epochs)
```

---

## Model Selection

### 🎯 เลือกโมเดลตาม Use Case

```python
# 🏃 Real-time (> 30 FPS)
- yolo12n.pt: Mobile, IoT
- yolo12s.pt: Edge devices

# ⚡ Fast (20-30 FPS)
- yolo12m.pt: Desktop, Server

# 🎯 Accurate (< 20 FPS)
- yolo12l.pt: High accuracy
- yolo12x.pt: Production, Benchmarking

# 🤔 ไม่แน่ใจ?
→ เริ่มจาก yolo12m.pt
```

### 📊 Benchmarking

```python
# เปรียบเทียบก่อนตัดสินใจ
from examples.09_model_comparison import ModelComparator

comparator = ModelComparator([
    'yolo12n.pt',
    'yolo12s.pt',
    'yolo12m.pt'
])

# วัด speed
speed = comparator.benchmark_speed('test.jpg', runs=100)

# วัด accuracy
accuracy = comparator.benchmark_accuracy('data.yaml')

# สร้างรายงาน
comparator.create_comparison_report(speed, accuracy)
```

---

## Inference

### ⚡ Optimization

```python
# 1. ใช้ FP16 (เร็วขึ้น ~2x บน GPU)
model = YOLO('yolo12n.pt')
results = model('image.jpg', half=True)

# 2. Batch Processing
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
results = model(images, batch=3)

# 3. Lower Resolution (เร็วขึ้น ~2-3x)
results = model('image.jpg', imgsz=416)  # แทน 640

# 4. Export TensorRT (เร็วที่สุด บน NVIDIA GPU)
model.export(format='engine', half=True)
model_trt = YOLO('yolo12n.engine')
results = model_trt('image.jpg')  # เร็วกว่า ~3-5x
```

### 🎯 Tuning Parameters

```python
# การตั้งค่าตามสถานการณ์

# 1. เน้นความแม่นยำ
results = model(
    'image.jpg',
    conf=0.3,    # ต่ำ → จับได้มากขึ้น
    iou=0.8,     # สูง → แม่นกว่า
    imgsz=1280   # ใหญ่ → เห็นรายละเอียดมากขึ้น
)

# 2. เน้นความเร็ว
results = model(
    'image.jpg',
    conf=0.6,    # สูง → จับน้อยลง, เร็วขึ้น
    iou=0.5,     # ต่ำ → ประมวลผลเร็วขึ้น
    imgsz=416    # เล็ก → เร็วขึ้นมาก
)

# 3. สมดุล (แนะนำ)
results = model(
    'image.jpg',
    conf=0.5,
    iou=0.7,
    imgsz=640
)
```

---

## Deployment

### 🐳 Docker

```dockerfile
# Dockerfile (แนะนำ)
FROM ultralytics/ultralytics:latest

WORKDIR /app

# Copy model และ code
COPY best.pt /app/models/
COPY app.py /app/
COPY requirements.txt /app/

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# Build
docker build -t yolo12-api:v1.0 .

# Run
docker run -d \
  --name yolo12 \
  -p 8000:8000 \
  --gpus all \
  --restart unless-stopped \
  yolo12-api:v1.0

# Logs
docker logs -f yolo12
```

### 📡 API Design

```python
# ดูตัวอย่างเต็มที่ examples/10_production_deployment.py

from fastapi import FastAPI, File, HTTPException
from ultralytics import YOLO
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()
model = YOLO('best.pt')

@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = 0.5,
    timeout: int = 30
):
    """Detect objects with timeout"""
    try:
        # Timeout protection
        with TimeoutContext(timeout):
            results = model(image, conf=conf)

        return {"detections": results[0].tojson()}

    except TimeoutError:
        raise HTTPException(status_code=408, detail="Request timeout")
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Rate limiting
from fastapi_limiter import FastAPILimiter
from fastapi_limiter.depends import RateLimiter

@app.post("/detect", dependencies=[Depends(RateLimiter(times=100, seconds=60))])
async def detect(...):
    ...
```

---

## Production

### 🔒 Security

```python
# 1. ตรวจสอบ Input
from PIL import Image
import io

def validate_image(file_bytes):
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()  # ตรวจสอบว่าเป็นภาพจริง

        # จำกัดขนาด
        if img.width > 4096 or img.height > 4096:
            raise ValueError("Image too large")

        # จำกัด format
        if img.format not in ['JPEG', 'PNG']:
            raise ValueError("Unsupported format")

        return True
    except:
        return False

# 2. Sanitize Output
def sanitize_detections(results):
    # เอาแค่ข้อมูลที่จำเป็น
    return {
        'num_detections': len(results.boxes),
        'detections': [
            {
                'class': model.names[int(box.cls)],
                'confidence': float(box.conf),
                'bbox': [float(x) for x in box.xyxy[0]]
            }
            for box in results.boxes
        ]
    }
```

### 📊 Monitoring

```python
# 1. Prometheus Metrics
from prometheus_client import Counter, Histogram, Gauge

request_count = Counter('yolo_requests_total', 'Total requests')
request_duration = Histogram('yolo_request_duration_seconds', 'Request duration')
active_requests = Gauge('yolo_active_requests', 'Active requests')

@app.post("/detect")
@request_duration.time()
async def detect(...):
    request_count.inc()
    active_requests.inc()
    try:
        ...
    finally:
        active_requests.dec()

# 2. Logging
import logging
from pythonjsonlogger import jsonlogger

handler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter()
handler.setFormatter(formatter)
logger.addHandler(handler)

logger.info("Detection completed", extra={
    'model': 'yolo12m',
    'inference_time': 0.05,
    'num_detections': 3,
    'image_size': (640, 480)
})
```

### 🔄 Graceful Shutdown

```python
import signal
import sys

def signal_handler(signum, frame):
    logger.info("Shutting down gracefully...")

    # ปิด model
    del model

    # ปิด connections
    # ...

    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)
```

### 🧪 Testing

```python
# 1. Unit Tests
import pytest

def test_detection():
    model = YOLO('yolo12n.pt')
    results = model('test_image.jpg')

    assert len(results) == 1
    assert results[0].boxes is not None

# 2. Load Testing
from locust import HttpUser, task, between

class YOLOUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def detect(self):
        with open('test.jpg', 'rb') as f:
            self.client.post("/detect", files={"file": f})

# Run: locust -f locustfile.py

# 3. Integration Tests
def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_api_detect():
    with open('test.jpg', 'rb') as f:
        response = client.post("/detect", files={"file": f})

    assert response.status_code == 200
    data = response.json()
    assert 'detections' in data
```

---

## 🎯 Performance Tips

### 🚀 Speed Optimization

```python
# 1. Model Quantization
import torch
model_int8 = torch.quantization.quantize_dynamic(
    model.model,
    {torch.nn.Conv2d},
    dtype=torch.qint8
)
# เล็กลง ~4x, เร็วขึ้น ~2x

# 2. Model Pruning
import torch.nn.utils.prune as prune

for module in model.model.modules():
    if isinstance(module, torch.nn.Conv2d):
        prune.l1_unstructured(module, name='weight', amount=0.3)

# 3. ONNX + TensorRT
model.export(format='onnx')
# แปลง ONNX → TensorRT ด้วย trtexec
```

### 💾 Memory Optimization

```python
# 1. ล้าง Cache
import torch
torch.cuda.empty_cache()

# 2. ใช้ Gradient Checkpointing (training)
model.train(data='data.yaml', amp=True)

# 3. Mixed Precision
from torch.cuda.amp import autocast

with autocast():
    results = model(image)
```

---

## 📝 Checklist

### Pre-Training
- [ ] Dataset มีคุณภาพดี
- [ ] Label ถูกต้องครบถ้วน
- [ ] แบ่ง train/val/test แล้ว
- [ ] Augmentation เหมาะสม
- [ ] มี validation strategy

### Training
- [ ] Monitor loss curves
- [ ] Check overfitting
- [ ] Save best model
- [ ] Log experiments
- [ ] Validate on test set

### Pre-Deployment
- [ ] Benchmark speed และ accuracy
- [ ] Test บน real data
- [ ] Profile memory usage
- [ ] Export เป็น production format
- [ ] เขียน tests

### Production
- [ ] Setup monitoring
- [ ] Implement logging
- [ ] Add error handling
- [ ] Security measures
- [ ] Documentation
- [ ] Graceful shutdown

---

<div align="center">

**🏆 Follow these best practices for success!**

[⬅️ กลับหน้าหลัก](../README.md)

</div>
