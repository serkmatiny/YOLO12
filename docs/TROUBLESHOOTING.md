# 🔧 คู่มือแก้ปัญหา YOLO12 (Troubleshooting Guide)

> **"99% ของปัญหา AI = ปัญหาคน 1% = ปัญหาจริง"** 😅

---

## 📋 สารบัญ

1. [🚀 ปัญหาการติดตั้ง](#-ปัญหาการติดตั้ง)
2. [🖼️ ปัญหาการโหลดภาพ/วิดีโอ](#️-ปัญหาการโหลดภาพวิดีโอ)
3. [🤖 ปัญหาการโหลดโมเดล](#-ปัญหาการโหลดโมเดล)
4. [💾 ปัญหา Memory & GPU](#-ปัญหา-memory--gpu)
5. [🎯 ปัญหาความแม่นยำ](#-ปัญหาความแม่นยำ)
6. [⚡ ปัญหาความเร็ว](#-ปัญหาความเร็ว)
7. [🏋️ ปัญหาการ Train](#️-ปัญหาการ-train)
8. [📦 ปัญหาการ Export](#-ปัญหาการ-export)
9. [🔨 เครื่องมือช่วยแก้ปัญหา](#-เครื่องมือช่วยแก้ปัญหา)

---

## 🚀 ปัญหาการติดตั้ง

### ❌ Error: "ModuleNotFoundError: No module named 'ultralytics'"

**สาเหตุ:** ยังไม่ได้ติดตั้ง ultralytics

**วิธีแก้:**
```bash
# ติดตั้ง ultralytics
pip install ultralytics

# ตรวจสอบว่าติดตั้งสำเร็จ
python -c "import ultralytics; print(ultralytics.__version__)"
```

**มุกตลก:**
> "เหมือนจะขับรถ แต่ยังไม่มีรถ 😂"

---

### ❌ Error: "pip: command not found"

**สาเหตุ:** ยังไม่ได้ติดตั้ง Python หรือติดตั้งไม่ถูกต้อง

**วิธีแก้:**

**Windows:**
1. ดาวน์โหลด Python จาก [python.org](https://python.org)
2. ติดตั้ง และเลือก **"Add Python to PATH"** ✅
3. เปิด Command Prompt ใหม่
4. ทดสอบ: `python --version`

**macOS:**
```bash
# ติดตั้งผ่าน Homebrew
brew install python

# หรือดาวน์โหลดจาก python.org
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install python3 python3-pip
```

**มุกตลก:**
> "ลืมติดตั้ง Python เหมือนลืมใส่เชื้อเพลิงก่อนขับรถ ⛽"

---

### ❌ Error: "ERROR: Could not install packages due to an OSError"

**สาเหตุ:** ไม่มีสิทธิ์เขียนไฟล์ หรือ path ยาวเกินไป

**วิธีแก้:**

**Windows:**
```bash
# ติดตั้งสำหรับ user ปัจจุบัน (ไม่ต้อง admin)
pip install ultralytics --user

# หรือใช้ virtual environment (แนะนำ!)
python -m venv yolo_env
yolo_env\Scripts\activate
pip install ultralytics
```

**macOS/Linux:**
```bash
# ใช้ --user
pip install ultralytics --user

# หรือ virtual environment
python3 -m venv yolo_env
source yolo_env/bin/activate
pip install ultralytics
```

**มุกตลก:**
> "ปัญหาสิทธิ์เหมือนไปบ้านเพื่อน แต่ไม่ได้รับอนุญาตเข้า 🚪🔒"

---

### ❌ Error: "ImportError: DLL load failed" (Windows)

**สาเหตุ:** ขาด Visual C++ Redistributable

**วิธีแก้:**
1. ดาวน์โหลด [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
2. ติดตั้ง
3. รีสตาร์ทคอมพิวเตอร์
4. ลองใหม่อีกครั้ง

---

### ❌ Error: "torch is not available"

**สาเหตุ:** ยังไม่ได้ติดตั้ง PyTorch หรือเวอร์ชันไม่ตรง

**วิธีแก้:**

```bash
# ติดตั้ง PyTorch (CPU version)
pip install torch torchvision

# ติดตั้ง PyTorch (GPU version - CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# ตรวจสอบ
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

**มุกตลก:**
> "YOLO12 ต้องการ PyTorch เหมือนร้านกาแฟต้องมีเครื่องชงกาแฟ ☕"

---

## 🖼️ ปัญหาการโหลดภาพ/วิดีโอ

### ❌ Error: "cv2.error: OpenCV(4.x) error"

**สาเหตุ:** ภาพ/วิดีโอไม่ถูกต้อง หรือ path ผิด

**วิธีแก้:**

```python
import cv2
from pathlib import Path

# วิธีที่ 1: ตรวจสอบว่าไฟล์มีจริงไหม
image_path = 'my_image.jpg'
if not Path(image_path).exists():
    print(f"❌ ไม่พบไฟล์: {image_path}")
else:
    print(f"✅ พบไฟล์: {image_path}")

# วิธีที่ 2: ลองโหลดด้วย OpenCV
img = cv2.imread(image_path)
if img is None:
    print("❌ ไม่สามารถอ่านไฟล์ได้ (อาจเสียหาย)")
else:
    print(f"✅ โหลดสำเร็จ! ขนาด: {img.shape}")

# วิธีที่ 3: ใช้ path แบบ absolute
from pathlib import Path
image_path = Path('my_image.jpg').resolve()
print(f"Full path: {image_path}")
```

**เคล็ดลับ:**
- ✅ ใช้ forward slash: `images/dog.jpg`
- ✅ หรือ raw string: `r"C:\images\dog.jpg"`
- ❌ อย่าใช้ backslash: `C:\images\dog.jpg` (ผิด!)

**มุกตลก:**
> "ภาพไม่โหลด เหมือนกดปุ่มลิฟต์ แต่ลืมเดินเข้าไป 😅"

---

### ❌ ภาพ/วิดีโอมีภาษาไทยใน path ไม่ทำงาน

**ตัวอย่าง:** `รูปภาพ/สุนัข.jpg` ❌

**สาเหตุ:** OpenCV ไม่รองรับ Unicode ใน path

**วิธีแก้:**

```python
import cv2
import numpy as np

def imread_unicode(path):
    """โหลดภาพที่มีภาษาไทยใน path"""
    stream = open(path, "rb")
    bytes = bytearray(stream.read())
    numpyarray = np.asarray(bytes, dtype=np.uint8)
    img = cv2.imdecode(numpyarray, cv2.IMREAD_COLOR)
    return img

# ใช้งาน
img = imread_unicode('รูปภาพ/สุนัข.jpg')

# หรือ วิธีง่ายๆ: เปลี่ยนชื่อไฟล์เป็นภาษาอังกฤษ
# รูปภาพ/สุนัข.jpg → images/dog.jpg ✅
```

**มุกตลก:**
> "OpenCV เข้าใจภาษาอังกฤษอย่างเดียว ภาษาไทยงง 🤷"

---

### ❌ วิดีโอไม่เล่น / FPS = 0

**วิธีแก้:**

```python
import cv2

# ตรวจสอบวิดีโอ
cap = cv2.VideoCapture('video.mp4')

# ตรวจสอบว่าเปิดได้ไหม
if not cap.isOpened():
    print("❌ ไม่สามารถเปิดวิดีโอได้")
    # วิธีแก้:
    # 1. ตรวจสอบ path
    # 2. ติดตั้ง codec: pip install opencv-python-headless
    # 3. ลองแปลงเป็น .mp4 (H.264 codec)
else:
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"✅ FPS: {fps}")

    if fps == 0:
        print("⚠️ ไม่สามารถอ่าน FPS ได้ ใช้ค่าเริ่มต้น 30")
        fps = 30

cap.release()
```

**มุกตลก:**
> "วิดีโอเปิดไม่ได้ เหมือนซื้อโทรทัศน์ แต่ไม่มีสัญญาณ 📺"

---

## 🤖 ปัญหาการโหลดโมเดล

### ❌ Error: "FileNotFoundError: yolo12n.pt not found"

**สาเหตุ:** โมเดลยังไม่ได้ดาวน์โหลด

**วิธีแก้:**

```python
from ultralytics import YOLO

# YOLO จะดาวน์โหลดอัตโนมัติครั้งแรก
model = YOLO('yolo12n.pt')  # ดาวน์โหลดถ้ายังไม่มี

# หรือดาวน์โหลดก่อน
from ultralytics.utils.downloads import attempt_download_asset
attempt_download_asset('yolo12n.pt')
```

**ตำแหน่งที่โมเดลถูกบันทึก:**
- **Windows:** `C:\Users\{username}\.ultralytics\weights\`
- **macOS/Linux:** `~/.ultralytics/weights/`

**มุกตลก:**
> "โมเดลไม่มี เหมือนไปสอบ แต่ลืมเตรียมตัว 📚"

---

### ❌ Error: "RuntimeError: Unsupported model format"

**สาเหตุ:** ไฟล์โมเดลเสียหาย หรือเวอร์ชันไม่ตรง

**วิธีแก้:**

```bash
# ลบโมเดลเก่า
rm ~/.ultralytics/weights/yolo12n.pt  # macOS/Linux
# หรือ
del C:\Users\{username}\.ultralytics\weights\yolo12n.pt  # Windows

# ดาวน์โหลดใหม่
python -c "from ultralytics import YOLO; YOLO('yolo12n.pt')"
```

---

### ❌ โมเดลโหลดช้ามาก

**สาเหตุ:** ดาวน์โหลดจากอินเทอร์เน็ต

**วิธีแก้:**

```python
# วิธีที่ 1: ดาวน์โหลดแบบ manual
# 1. ดาวน์โหลดจาก: https://github.com/ultralytics/assets/releases
# 2. วางไฟล์ใน ~/.ultralytics/weights/

# วิธีที่ 2: ระบุ path โดยตรง
from ultralytics import YOLO

# ถ้ามีไฟล์อยู่แล้ว
model = YOLO('/path/to/yolo12n.pt')

# ดาวน์โหลดครั้งเดียว ใช้ได้เรื่อยๆ
```

**ขนาดโมเดล:**
- yolo12n.pt: ~6 MB
- yolo12s.pt: ~22 MB
- yolo12m.pt: ~50 MB
- yolo12l.pt: ~88 MB
- yolo12x.pt: ~136 MB

---

## 💾 ปัญหา Memory & GPU

### ❌ Error: "CUDA out of memory"

**สาเหตุ:** GPU Memory ไม่พอ

**วิธีแก้แบบง่าย:**

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# วิธีที่ 1: ลด batch size
results = model.train(data='data.yaml', batch=4)  # ลดจาก 16 เป็น 4

# วิธีที่ 2: ลดขนาดภาพ
results = model.train(data='data.yaml', imgsz=416)  # ลดจาก 640

# วิธีที่ 3: ใช้โมเดลเล็กกว่า
model = YOLO('yolo12n.pt')  # แทน yolo12x.pt

# วิธีที่ 4: ใช้ CPU แทน (ช้า แต่ไม่มีปัญหา memory)
results = model.train(data='data.yaml', device='cpu')
```

**วิธีแก้แบบละเอียด:**

```python
import torch
import gc

# ล้าง GPU cache
torch.cuda.empty_cache()
gc.collect()

# ตรวจสอบ memory ที่ใช้
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    print(f"Reserved: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")

# ปิด gradient ถ้าไม่ได้ train
with torch.no_grad():
    results = model('image.jpg')
```

**ตารางแนะนำ batch size:**

| GPU VRAM | Batch Size | Image Size | Model |
|----------|------------|------------|-------|
| 4 GB | 2-4 | 416 | yolo12n |
| 6 GB | 4-8 | 640 | yolo12n/s |
| 8 GB | 8-16 | 640 | yolo12m |
| 12 GB | 16-32 | 640 | yolo12l |
| 16+ GB | 32-64 | 640 | yolo12x |

**มุกตลก:**
> "GPU memory เต็ม เหมือนกระเป๋าสตางค์หมด ต้องใช้จ่ายให้น้อยลง 💸"

---

### ❌ Error: "RuntimeError: CUDA error: device-side assert triggered"

**สาเหตุ:** ปัญหา label หรือ class ไม่ตรงกับ dataset

**วิธีแก้:**

```python
# ตรวจสอบ data.yaml
"""
# data.yaml
names: ['person', 'car', 'dog']  # 3 classes (0, 1, 2)

# ถ้า label file มี class 3 → Error!
# label ต้องเป็น 0, 1, 2 เท่านั้น
"""

# Debug mode
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# แล้วรันใหม่ จะได้ error message ละเอียดกว่า
```

---

### ❌ GPU ไม่ทำงาน (ใช้ CPU แทน)

**ตรวจสอบ:**

```python
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ ไม่พบ GPU! กำลังใช้ CPU")
```

**วิธีแก้:**

1. **ติดตั้ง CUDA-enabled PyTorch:**
```bash
# สำหรับ CUDA 12.1
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# สำหรับ CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

2. **ตรวจสอบ NVIDIA Driver:**
```bash
nvidia-smi
```

3. **บังคับใช้ GPU:**
```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')
results = model('image.jpg', device=0)  # 0 = GPU แรก
```

**มุกตลก:**
> "GPU ไม่ทำงาน เหมือนมีรถสปอร์ต แต่ขับได้แค่เกียร์ 1 😅"

---

## 🎯 ปัญหาความแม่นยำ

### ❌ ตรวจจับไม่เจอ (No detections)

**สาเหตุและวิธีแก้:**

**1. Confidence threshold สูงเกินไป**
```python
# ปัญหา
results = model('image.jpg', conf=0.8)  # สูงเกิน!

# แก้ไข
results = model('image.jpg', conf=0.25)  # ลดลง
```

**2. วัตถุไม่อยู่ใน 80 classes**
```python
# แสดง classes ที่รู้จัก
print(model.names)
# {0: 'person', 1: 'bicycle', 2: 'car', ...}

# ถ้าต้องการตรวจจับของพิเศษ → ต้อง train โมเดลเอง!
```

**3. ภาพมืดเกินไป/เบลอ/มุมแปลก**
```python
import cv2

# ปรับแต่งภาพก่อนตรวจจับ
img = cv2.imread('dark.jpg')

# เพิ่มความสว่าง
img = cv2.convertScaleAbs(img, alpha=1.5, beta=30)

# Denoise
img = cv2.fastNlMeansDenoisingColored(img)

# ตรวจจับ
results = model(img)
```

**4. ใช้โมเดลเล็กเกินไป**
```python
# ลอง: yolo12n → yolo12s → yolo12m → yolo12l
model = YOLO('yolo12m.pt')  # แม่นกว่า yolo12n
```

**มุกตลก:**
> "AI ไม่เจอ เหมือนหา Wi-Fi ในป่า 📶❌"

---

### ❌ ตรวจจับผิด (False Positives)

**วิธีแก้:**

```python
# เพิ่ม confidence threshold
results = model('image.jpg', conf=0.6)  # เพิ่มจาก 0.25

# เพิ่ม IOU threshold (ลด overlapping boxes)
results = model('image.jpg', iou=0.6)  # เพิ่มจาก 0.45

# ใช้ NMS (Non-Maximum Suppression)
results = model('image.jpg', max_det=100, agnostic_nms=True)

# กรองเฉพาะ class ที่ต้องการ
results = model('image.jpg', classes=[0, 2])  # เฉพาะ person, car
```

---

### ❌ ตรวจจับได้ แต่กรอบไม่ตรง

**สาเหตุ:** โมเดลยังไม่เคย fine-tune กับข้อมูลของคุณ

**วิธีแก้:**

```python
# Train โมเดลด้วยข้อมูลของคุณเอง
from ultralytics import YOLO

model = YOLO('yolo12n.pt')  # เริ่มจาก pre-trained

# Fine-tune
results = model.train(
    data='your_data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    patience=10
)

# ใช้โมเดลที่ train แล้ว
best_model = YOLO('runs/detect/train/weights/best.pt')
results = best_model('test.jpg')
```

**มุกตลก:**
> "โมเดลยังไม่เคยเรียน เหมือนให้เด็กอนุบาลสอบมหาลัย 👶📚"

---

## ⚡ ปัญหาความเร็ว

### ❌ ช้ามาก (Low FPS)

**สาเหตุและวิธีแก้:**

**1. ใช้ CPU แทน GPU**
```python
import torch

# ตรวจสอบ
print(torch.cuda.is_available())  # ต้องเป็น True

# บังคับใช้ GPU
results = model('image.jpg', device=0)
```

**2. ใช้โมเดลใหญ่เกินไป**
```python
# ลดขนาดโมเดล
model = YOLO('yolo12n.pt')  # เร็วสุด!

# แทน
# model = YOLO('yolo12x.pt')  # ช้าสุด
```

**3. ภาพใหญ่เกินไป**
```python
# ลดขนาดภาพ
results = model('image.jpg', imgsz=416)  # แทน 640 หรือ 1280
```

**4. ไม่ได้ใช้ optimization**
```python
# ใช้ Half-precision (FP16)
results = model('image.jpg', half=True)  # เร็วขึ้น 2 เท่า!

# Stream mode สำหรับวิดีโอ
results = model('video.mp4', stream=True)
for r in results:
    # ประมวลผลทีละ frame
    pass
```

**Benchmark:**
```python
import time
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Warm up
for _ in range(10):
    _ = model('test.jpg', verbose=False)

# Benchmark
num_runs = 100
start = time.time()
for _ in range(num_runs):
    _ = model('test.jpg', verbose=False)
end = time.time()

avg_time = (end - start) / num_runs
fps = 1 / avg_time
print(f"Average: {avg_time*1000:.2f} ms/image")
print(f"FPS: {fps:.2f}")
```

**มุกตลก:**
> "AI ช้า เหมือนอินเทอร์เน็ตหมู่บ้าน 🐌"

---

### ❌ FPS ไม่เสถียร (Stuttering)

**วิธีแก้:**

```python
# 1. ปิด verbose
results = model('image.jpg', verbose=False)

# 2. ปิด visualization
results = model('image.jpg', visualize=False)

# 3. ใช้ stream mode
for result in model('video.mp4', stream=True):
    # ประมวลผล
    pass

# 4. ลด logging
import logging
logging.getLogger('ultralytics').setLevel(logging.WARNING)
```

---

## 🏋️ ปัญหาการ Train

### ❌ Loss ไม่ลด / NaN

**สาเหตุและวิธีแก้:**

**1. Learning rate สูงเกินไป**
```python
results = model.train(
    data='data.yaml',
    lr0=0.001,  # ลดลงจาก 0.01
    lrf=0.01
)
```

**2. Batch size เล็กเกินไป**
```python
results = model.train(
    data='data.yaml',
    batch=16  # เพิ่มจาก 4 (ถ้า GPU พอ)
)
```

**3. Label ผิด**
```python
# ตรวจสอบ label
from ultralytics import YOLO

# Validate dataset
model = YOLO('yolo12n.pt')
model.val(data='data.yaml')  # ดู error ได้
```

**4. Mixed precision issues**
```python
results = model.train(
    data='data.yaml',
    amp=False  # ปิด automatic mixed precision
)
```

**มุกตลก:**
> "Loss ไม่ลด เหมือนลดน้ำหนักแต่ยังกินบุฟเฟต์ 🍔"

---

### ❌ Overfitting

**อาการ:** train loss ลด แต่ val loss ไม่ลด หรือเพิ่มขึ้น

**วิธีแก้:**

```python
results = model.train(
    data='data.yaml',
    epochs=100,

    # Data Augmentation
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    flipud=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,

    # Early stopping
    patience=20,

    # Dropout
    dropout=0.1
)
```

---

### ❌ Training ช้ามาก

**วิธีแก้:**

```python
results = model.train(
    data='data.yaml',

    # ใช้ GPU
    device=0,

    # Multi-GPU
    # device=[0, 1],  # ใช้ 2 GPUs

    # เพิ่ม workers
    workers=8,

    # ปิด plots
    plots=False,

    # Cache images (ใช้ RAM แทน disk)
    cache=True  # หรือ 'ram' หรือ 'disk'
)
```

**มุกตลก:**
> "Training ช้า เหมือนโหลด Netflix ด้วย Dial-up 📞"

---

## 📦 ปัญหาการ Export

### ❌ Export ไม่ได้

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Export เป็น ONNX
try:
    model.export(format='onnx')
    print("✅ Export สำเร็จ!")
except Exception as e:
    print(f"❌ Error: {e}")

    # วิธีแก้
    # 1. Update dependencies
    # pip install onnx onnxruntime --upgrade

    # 2. ลด opset version
    model.export(format='onnx', opset=12)
```

---

## 🔨 เครื่องมือช่วยแก้ปัญหา

### 1. ตรวจสอบระบบ

```python
from ultralytics import checks

# ตรวจสอบทุกอย่าง
checks()

# Output:
# ✅ Python version
# ✅ ultralytics version
# ✅ torch version
# ✅ CUDA available
# etc.
```

### 2. Validate Dataset

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# ตรวจสอบ dataset
model.val(data='data.yaml')

# จะบอกปัญหา:
# - Label ผิด
# - Class ไม่ตรง
# - ภาพเสียหาย
```

### 3. Debug Mode

```python
import logging

# เปิด debug logging
logging.basicConfig(level=logging.DEBUG)

# หรือเฉพาะ ultralytics
logging.getLogger('ultralytics').setLevel(logging.DEBUG)
```

### 4. Profiling

```python
import cProfile
import pstats

def run_yolo():
    from ultralytics import YOLO
    model = YOLO('yolo12n.pt')
    results = model('image.jpg')

# Profile
cProfile.run('run_yolo()', 'profile_stats')

# แสดงผล
p = pstats.Stats('profile_stats')
p.sort_stats('cumulative')
p.print_stats(20)  # Top 20 ช้าสุด
```

---

## 🆘 ขอความช่วยเหลือ

### 1. Official Documentation
- [Ultralytics Docs](https://docs.ultralytics.com)
- [YOLO12 GitHub](https://github.com/ultralytics/ultralytics)

### 2. Community
- [GitHub Issues](https://github.com/ultralytics/ultralytics/issues)
- [Discord](https://discord.com/invite/ultralytics)
- [Forum](https://community.ultralytics.com)

### 3. วิธีถามที่ดี

**❌ คำถามที่ไม่ดี:**
```
"มันไม่ทำงาน ช่วยหน่อย"
```

**✅ คำถามที่ดี:**
```
**ปัญหา:** โมเดล YOLO12n ตรวจจับไม่เจอคนในภาพ

**สภาพแวดล้อม:**
- OS: Windows 11
- Python: 3.10.5
- ultralytics: 8.1.0
- GPU: RTX 3060 (6GB)

**โค้ด:**
```python
from ultralytics import YOLO
model = YOLO('yolo12n.pt')
results = model('people.jpg', conf=0.5)
print(len(results[0].boxes))  # Output: 0
```

**สิ่งที่ลองแล้ว:**
1. ลด conf เป็น 0.25 - ยังไม่เจอ
2. ลองภาพอื่น - เจอบ้าง ไม่เจอบ้าง
3. ตรวจสอบ classes - มี 'person' (class 0)

**ภาพแนบ:** [link to image]

**คาดหวัง:** ควรเจอคน 3 คนในภาพ
```

**มุกตลก:**
> "ถามคำถามดีๆ = ได้คำตอบเร็วขึ้น 10 เท่า! 🚀"

---

## 📊 Troubleshooting Flowchart

```
┌─────────────────┐
│ มีปัญหาอะไร?    │
└────────┬────────┘
         │
         ├─→ ติดตั้งไม่ได้ → ดูหัวข้อ "ปัญหาการติดตั้ง"
         │
         ├─→ โหลดไม่ได้ → ดูหัวข้อ "ปัญหาการโหลดภาพ/โมเดล"
         │
         ├─→ Out of Memory → ดูหัวข้อ "ปัญหา Memory & GPU"
         │
         ├─→ ตรวจจับไม่ถูก → ดูหัวข้อ "ปัญหาความแม่นยำ"
         │
         ├─→ ช้า → ดูหัวข้อ "ปัญหาความเร็ว"
         │
         ├─→ Train ไม่ได้ → ดูหัวข้อ "ปัญหาการ Train"
         │
         └─→ อื่นๆ → ดู FAQ หรือถามใน Community
```

---

## 🎯 บทสรุป

**Golden Rules ในการแก้ปัญหา:**

1. **อ่าน Error Message** - 80% ของคำตอบอยู่ใน error message
2. **Google มัน** - คนอื่นเคยเจอมาก่อนแน่ๆ
3. **ตรวจสอบพื้นฐาน** - เวอร์ชัน, path, GPU, memory
4. **ลองทีละอย่าง** - แก้ทีละอย่าง จะรู้ว่าอะไรได้ผล
5. **ถาม Community** - อย่ากลัวถาม แต่ถามให้ดี!

**มุกตลกท้ายเรื่อง:**
> **Debugging คือ:**
> - 10% เขียนโค้ด
> - 20% อ่าน docs
> - 70% จ้องหน้าจอแล้วถาม "ทำไมมึงไม่ทำงาน!?" 😤
>
> **แต่เมื่อแก้ได้:**
> - 100% ความสุข! 🎉

---

<div align="center">

**Remember: Every expert was once a beginner who refused to give up! 💪**

[⬅️ กลับหน้าหลัก](../README.md) | [📖 FAQ](FAQ.md) | [💡 Tips & Tricks](TIPS_AND_TRICKS.md)

</div>

---

**Made with ❤️ (and lots of debugging) | 2025**
