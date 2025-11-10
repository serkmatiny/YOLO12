# ❓ คำถามที่พบบ่อย (FAQ) และ Troubleshooting

> คำตอบสำหรับคำถามยอดนิยมและวิธีแก้ปัญหาที่พบบ่อย

---

## 📚 สารบัญ

- [การติดตั้ง](#การติดตั้ง)
- [การใช้งานพื้นฐาน](#การใช้งานพื้นฐาน)
- [Training](#training)
- [Performance](#performance)
- [Deployment](#deployment)
- [ข้อผิดพลาดทั่วไป](#ข้อผิดพลาดทั่วไป)

---

## การติดตั้ง

### Q1: ติดตั้ง YOLO12 ยังไง?

```bash
# ง่ายที่สุด
pip install ultralytics

# หรือจาก source
git clone https://github.com/sunsmarterjie/yolov12
cd yolov12
pip install -e .
```

### Q2: ต้องการ GPU หรือไม่?

**A**: ไม่จำเป็น แต่แนะนำ

- ✅ **CPU**: ใช้ได้ แต่ช้า (~5-10 FPS)
- ⚡ **GPU**: เร็วกว่า (~30-60 FPS)
- 🚀 **GPU แนะนำ**: NVIDIA RTX 3060 ขึ้นไป

### Q3: ติดตั้งแล้ว import ไม่ได้

```python
# ❌ Error
ModuleNotFoundError: No module named 'ultralytics'

# ✅ แก้
pip install ultralytics --upgrade

# ตรวจสอบ
python -c "from ultralytics import YOLO; print('OK')"
```

### Q4: CUDA not available แม้มี GPU

```bash
# ตรวจสอบ
python -c "import torch; print(torch.cuda.is_available())"

# ถ้า False → ติดตั้ง PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# ตรวจสอบอีกครั้ง
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## การใช้งานพื้นฐาน

### Q5: ใช้งานครั้งแรกต้องทำอะไร?

```python
from ultralytics import YOLO

# โหลดโมเดล (จะดาวน์โหลดอัตโนมัติครั้งแรก)
model = YOLO('yolo12n.pt')

# ตรวจจับ
results = model('image.jpg')

# แสดงผล
results[0].show()
```

### Q6: รองรับไฟล์อะไรบ้าง?

**รูปภาพ**:
- ✅ JPG, JPEG, PNG, BMP, TIFF, WEBP

**วิดีโอ**:
- ✅ MP4, AVI, MOV, MKV
- ✅ Stream (RTSP, HTTP)
- ✅ Webcam (0, 1, 2)

### Q7: เลือก model ขนาดไหนดี?

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| yolo12n | ⚡⚡⚡ | ⭐⭐ | Mobile, IoT |
| yolo12s | ⚡⚡ | ⭐⭐⭐ | Edge devices |
| yolo12m | ⚡ | ⭐⭐⭐⭐ | ใช้งานทั่วไป ⭐ |
| yolo12l | ⚡ | ⭐⭐⭐⭐ | High accuracy |
| yolo12x | ⚡ | ⭐⭐⭐⭐⭐ | Production |

**แนะนำ**: เริ่มจาก `yolo12m.pt`

### Q8: ตรวจจับช้ามาก ทำยังไง?

```python
# 1. ใช้ model เล็กลง
model = YOLO('yolo12n.pt')  # แทน yolo12x.pt

# 2. ลดขนาดภาพ
results = model('image.jpg', imgsz=416)  # แทน 640

# 3. ใช้ Half Precision (GPU)
results = model('image.jpg', half=True)

# 4. ลด confidence threshold
results = model('image.jpg', conf=0.5)  # แทน 0.25
```

### Q9: พบวัตถุน้อยเกินไป

```python
# ลด confidence threshold
results = model('image.jpg', conf=0.25)  # ลดจาก 0.5

# ลด IOU threshold
results = model('image.jpg', iou=0.5)   # ลดจาก 0.7

# เพิ่มขนาดภาพ
results = model('image.jpg', imgsz=1280)  # เพิ่มจาก 640
```

### Q10: พบวัตถุมากเกินไป (False Positives)

```python
# เพิ่ม confidence threshold
results = model('image.jpg', conf=0.7)  # เพิ่มจาก 0.5

# เพิ่ม IOU threshold
results = model('image.jpg', iou=0.8)   # เพิ่มจาก 0.7
```

---

## Training

### Q11: ต้องการข้อมูลกี่ภาพ?

**แนะนำ**:
- ✅ Transfer Learning: 100-500 ภาพ
- ✅ Fine-tuning: 500-2000 ภาพ
- ✅ Train ตั้งแต่ต้น: 5000+ ภาพ

**ต่อ class**:
- ✅ ขั้นต่ำ: 50 ภาพ/class
- ⭐ แนะนำ: 100-200 ภาพ/class

### Q12: รูปแบบ dataset อะไร?

```
# YOLO format (แนะนำ)
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   └── ...
│   └── val/
│       └── ...
├── labels/
│   ├── train/
│   │   ├── img1.txt
│   │   └── ...
│   └── val/
│       └── ...
└── data.yaml

# label format (img1.txt):
# class_id center_x center_y width height (normalized 0-1)
0 0.5 0.5 0.3 0.4
```

### Q13: Training ใช้เวลานานแค่ไหน?

**ประมาณการ** (100 epochs):

| Dataset Size | GPU | Time |
|-------------|-----|------|
| 100 ภาพ | RTX 3060 | ~30 นาที |
| 500 ภาพ | RTX 3060 | ~1-2 ชม. |
| 2000 ภาพ | RTX 3060 | ~4-6 ชม. |
| 10000 ภาพ | RTX 3060 | ~12-24 ชม. |

### Q14: Out of Memory ระหว่าง Training

```python
# ✅ แก้: ลด batch size
model.train(data='data.yaml', batch=8)  # ลดจาก 16

# หรือใช้ model เล็กลง
model = YOLO('yolo12n.pt')  # แทน yolo12x.pt

# หรือลดขนาดภาพ
model.train(data='data.yaml', imgsz=416)  # ลดจาก 640
```

### Q15: Training แล้วไม่แม่นขึ้น

**สาเหตุ**:
1. ❌ ข้อมูลน้อยเกินไป → เพิ่มข้อมูล
2. ❌ Label ผิด → ตรวจสอบ label
3. ❌ Augmentation มากเกิน → ลด augmentation
4. ❌ Learning rate สูงเกิน → ลด learning rate
5. ❌ Epochs น้อยเกิน → เพิ่ม epochs

```python
# แนะนำ
model.train(
    data='data.yaml',
    epochs=100,           # เพิ่มถ้าจำเป็น
    lr0=0.01,            # ลดถ้า loss กระโดด
    patience=20,         # early stopping
    augment=True,
    degrees=15,          # ปรับตามความเหมาะสม
)
```

### Q16: Validation mAP ไม่เปลี่ยน

```python
# เช็ค overfitting
# - Training loss ลง แต่ val loss ไม่ลง = Overfitting

# ✅ แก้
model.train(
    data='data.yaml',

    # เพิ่ม regularization
    weight_decay=0.0005,

    # เพิ่ม augmentation
    degrees=30,
    translate=0.2,
    scale=0.9,
    mixup=0.1,

    # เพิ่ม dropout (ถ้า custom model)
)
```

---

## Performance

### Q17: วัด FPS ยังไง?

```python
import time
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Warmup
for _ in range(10):
    _ = model('image.jpg', verbose=False)

# Benchmark
times = []
for _ in range(100):
    start = time.time()
    _ = model('image.jpg', verbose=False)
    times.append(time.time() - start)

fps = 1 / (sum(times) / len(times))
print(f"FPS: {fps:.1f}")
```

### Q18: เพิ่มความเร็วได้ไหม?

```python
# ✅ 1. ใช้ model เล็ก
model = YOLO('yolo12n.pt')

# ✅ 2. ลดขนาดภาพ
results = model('img.jpg', imgsz=416)

# ✅ 3. ใช้ FP16 (GPU)
results = model('img.jpg', half=True)

# ✅ 4. Export TensorRT (NVIDIA GPU)
model.export(format='engine')
model_trt = YOLO('yolo12n.engine')

# ✅ 5. Batch processing
results = model(['img1.jpg', 'img2.jpg'], batch=2)
```

### Q19: GPU ไม่ทำงาน/ช้า

```python
# ตรวจสอบ
import torch
print(f"CUDA: {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0)}")

# บังคับใช้ GPU
results = model('image.jpg', device=0)  # GPU 0

# หรือใช้ CPU
results = model('image.jpg', device='cpu')
```

---

## Deployment

### Q20: Export model ได้รูปแบบอะไรบ้าง?

```python
model = YOLO('yolo12n.pt')

# ✅ ONNX (แนะนำ - cross-platform)
model.export(format='onnx')

# ✅ TensorRT (NVIDIA GPU - เร็วที่สุด)
model.export(format='engine')

# ✅ TensorFlow
model.export(format='saved_model')  # SavedModel
model.export(format='tflite')        # TFLite (Mobile)

# ✅ CoreML (Apple)
model.export(format='coreml')

# ✅ OpenVINO (Intel)
model.export(format='openvino')
```

### Q21: Deploy บน Docker

```dockerfile
FROM ultralytics/ultralytics:latest

WORKDIR /app

COPY best.pt /app/
COPY app.py /app/

EXPOSE 8000

CMD ["python", "app.py"]
```

```bash
# Build & Run
docker build -t yolo12-api .
docker run -p 8000:8000 --gpus all yolo12-api
```

### Q22: สร้าง REST API

```python
# ดูตัวอย่างที่ examples/10_production_deployment.py
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO

app = FastAPI()
model = YOLO('yolo12n.pt')

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # อ่านภาพ
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # ตรวจจับ
    results = model(image)

    return {"detections": results[0].tojson()}

# รัน
# uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## ข้อผิดพลาดทั่วไป

### Error 1: "CUDA out of memory"

```python
# ✅ แก้
# 1. ลด batch size
model.train(data='data.yaml', batch=4)

# 2. ลดขนาดภาพ
model.train(data='data.yaml', imgsz=416)

# 3. ใช้ model เล็กลง
model = YOLO('yolo12n.pt')

# 4. ล้าง cache
import torch
torch.cuda.empty_cache()
```

### Error 2: "No module named 'cv2'"

```bash
# ✅ แก้
pip install opencv-python
```

### Error 3: "FileNotFoundError: data.yaml"

```python
# ✅ แก้: ใช้ path แบบ absolute
import os
data_path = os.path.abspath('data.yaml')
model.train(data=data_path)
```

### Error 4: "AttributeError: 'Results' object has no attribute 'boxes'"

```python
# ❌ ผิด
boxes = results.boxes  # results เป็น list!

# ✅ ถูก
boxes = results[0].boxes  # เลือก result แรก
```

### Error 5: "RuntimeError: Expected tensor for argument #1"

```python
# ❌ ผิด - ส่ง path แบบ str list
results = model(['image.jpg'])

# ✅ ถูก
results = model('image.jpg')
# หรือ
results = model(['image1.jpg', 'image2.jpg'])
```

### Error 6: "AssertionError: train, val, test must be > 0"

```yaml
# ✅ แก้: ตรวจสอบ data.yaml
path: /absolute/path/to/dataset  # ใช้ path เต็ม
train: images/train              # ต้องมีภาพ
val: images/val                  # ต้องมีภาพ

# และตรวจสอบว่ามีภาพจริงๆ
```

---

## 💡 Tips เพิ่มเติม

### Tip 1: Log ทุกอย่าง

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('yolo.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)
logger.info("Starting detection...")
```

### Tip 2: Monitor GPU

```python
import nvidia_smi

nvidia_smi.nvmlInit()
handle = nvidia_smi.nvmlDeviceGetHandleByIndex(0)

# ดู memory
info = nvidia_smi.nvmlDeviceGetMemoryInfo(handle)
print(f"GPU Memory: {info.used/1024**2:.0f}MB / {info.total/1024**2:.0f}MB")
```

### Tip 3: Profile Code

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# โค้ดที่ต้องการ profile
results = model('image.jpg')

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumtime')
stats.print_stats(10)  # top 10 slowest
```

---

## 📞 ยังหาคำตอบไม่เจอ?

- 📖 [Official Docs](https://docs.ultralytics.com/models/yolo12/)
- 💬 [Community Forum](https://community.ultralytics.com/)
- 🐛 [GitHub Issues](https://github.com/sunsmarterjie/yolov12/issues)
- 📧 [Email Support](mailto:support@ultralytics.com)

---

<div align="center">

**💪 Don't give up! การแก้ปัญหาคือส่วนหนึ่งของการเรียนรู้**

[⬅️ กลับหน้าหลัก](../README.md)

</div>
