# 📘 บทที่ 1: พื้นฐาน YOLO12

> เรียนรู้พื้นฐาน YOLO12 ตั้งแต่เริ่มต้น ไม่ต้องมีความรู้เดิม!

---

## 📚 สารบัญ

1. [YOLO คืออะไร?](#1-yolo-คืออะไร)
2. [ทำไมต้อง YOLO12?](#2-ทำไมต้อง-yolo12)
3. [การติดตั้ง](#3-การติดตั้ง)
4. [โครงสร้างพื้นฐาน](#4-โครงสร้างพื้นฐาน)
5. [ตัวอย่างแรก](#5-ตัวอย่างแรก)
6. [เข้าใจผลลัพธ์](#6-เข้าใจผลลัพธ์)
7. [Tips & Tricks](#7-tips--tricks)

---

## 1. YOLO คืออะไร?

### 🤔 Object Detection คืออะไร?

จินตนาการว่าคุณมีรูปภาพหนึ่งใบ และต้องการให้คอมพิวเตอร์บอกว่า:
- **มีอะไรบ้าง** ในรูป (เช่น คน, รถ, สุนัข)
- **อยู่ตรงไหน** (ตำแหน่ง x, y, width, height)
- **มั่นใจแค่ไหน** (ความแม่นยำ เช่น 95%)

นี่คือ **Object Detection** (การตรวจจับวัตถุ)!

### 🎯 YOLO = You Only Look Once

**YOLO** แปลว่า "คุณมองแค่ครั้งเดียว"

ในอดีต AI ต้อง:
1. แบ่งรูปเป็นส่วนเล็กๆ
2. ตรวจสอบทีละส่วน
3. รวมผลลัพธ์

แต่ YOLO ทำได้เพียง:
1. **มอง 1 ครั้ง** → รู้ทุกอย่างเลย! 🚀

**ผลลัพธ์**: เร็วกว่าเดิมมาก!

### 📊 ประวัติศาสตร์ YOLO

```
YOLOv1 (2016)  → เริ่มต้น แนวคิดใหม่
    ↓
YOLOv2 (2017)  → เร็วขึ้น
    ↓
YOLOv3 (2018)  → แม่นขึ้น
    ↓
YOLOv4 (2020)  → ปรับปรุงโครงสร้าง
    ↓
YOLOv5 (2020)  → ใช้งานง่ายขึ้น
    ↓
YOLOv6-v11     → พัฒนาต่อเนื่อง
    ↓
YOLO12 (2025)  → ใช้ Attention! 🎉
```

---

## 2. ทำไมต้อง YOLO12?

### 🆚 เปรียบเทียบกับรุ่นก่อน

| คุณสมบัติ | YOLOv11 | YOLO12 | ดีกว่า |
|-----------|---------|---------|--------|
| ความเร็ว (ms) | 1.65 | 1.64 | ✅ เร็วกว่า |
| ความแม่นยำ (mAP) | 39.4% | 40.6% | ✅ แม่นกว่า 1.2% |
| Parameters | 2.6M | 2.5M | ✅ เบากว่า |
| สถาปัตยกรรม | CNN | **Attention** | ✅ ทันสมัยกว่า |

### 🌟 จุดเด่นของ YOLO12

1. **Area Attention (A2)** 🔍
   - มองภาพเป็นส่วนๆ อย่างชาญฉลาด
   - ประมวลผลเร็วขึ้น ใช้หน่วยความจำน้อยลง

2. **R-ELAN Architecture** 🏗️
   - รวมข้อมูลจากหลายชั้นได้ดีขึ้น
   - เรียนรู้รูปแบบที่ซับซ้อนได้ง่ายขึ้น

3. **FlashAttention** ⚡
   - ลดการเข้าถึงหน่วยความจำ
   - เร็วเท่า CNN แต่แม่นเท่า Transformer!

4. **7×7 Separable Convolution** 🎯
   - ดึงคุณลักษณะออกมาได้ดีกว่า
   - ใช้พลังงานคำนวณน้อยกว่า

### 💼 ใช้งานได้จริงอะไรบ้าง?

- 🚗 **ยานยนต์**: ตรวจจับรถ คน สัญญาณไฟ
- 🏭 **โรงงาน**: ตรวจสอบความผิดปกติในสายการผลิต
- 🏥 **การแพทย์**: วิเคราะห์ภาพทางการแพทย์
- 🛒 **ร้านค้า**: นับจำนวนลูกค้า วิเคราะห์พฤติกรรม
- 📱 **มือถือ**: ฟิลเตอร์ AR, เกม
- 🎮 **กีฬา**: วิเคราะห์ท่าทาง สถิตินักกีฬา

---

## 3. การติดตั้ง

### 📋 ความต้องการระบบ

**ขั้นต่ำ**:
- Python 3.8 ขึ้นไป
- 4GB RAM
- CPU (ใช้ได้ แต่ช้า)

**แนะนำ**:
- Python 3.10+
- 8GB+ RAM
- GPU (NVIDIA CUDA)
- 10GB+ พื้นที่ว่าง

### 🔧 วิธีติดตั้ง

#### วิธีที่ 1: ติดตั้งผ่าน pip (ง่ายที่สุด) ⭐

```bash
# อัพเดท pip ก่อน
pip install --upgrade pip

# ติดตั้ง ultralytics (รวม YOLO12)
pip install ultralytics

# ตรวจสอบการติดตั้ง
yolo version
```

#### วิธีที่ 2: ติดตั้งจาก GitHub (ล่าสุด)

```bash
# Clone repository
git clone https://github.com/sunsmarterjie/yolov12
cd yolov12

# ติดตั้งแบบ development mode
pip install -e .

# หรือติดตั้งจาก requirements
pip install -r requirements.txt
```

#### วิธีที่ 3: ใช้ Conda (แนะนำสำหรับผู้เริ่มต้น)

```bash
# สร้าง environment ใหม่
conda create -n yolo12 python=3.10
conda activate yolo12

# ติดตั้ง packages
pip install ultralytics torch torchvision
```

### ✅ ทดสอบการติดตั้ง

```python
# ทดสอบใน Python
from ultralytics import YOLO

# ถ้าไม่มี error แสดงว่าติดตั้งสำเร็จ!
print("✅ YOLO12 พร้อมใช้งาน!")
```

### 🎮 ติดตั้ง GPU Support (Optional แต่แนะนำ)

```bash
# สำหรับ NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# ตรวจสอบ GPU
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}')"
```

---

## 4. โครงสร้างพื้นฐาน

### 🏗️ สถาปัตยกรรม YOLO12

YOLO12 ประกอบด้วย 3 ส่วนหลัก:

```
รูปภาพ (Input)
    ↓
┌─────────────────────┐
│   1. BACKBONE       │ ← ดึงคุณลักษณะจากภาพ
│   (R-ELAN + A2)     │
└─────────────────────┘
    ↓
┌─────────────────────┐
│   2. NECK           │ ← รวมข้อมูลหลายระดับ
│   (PAN-FPN)         │
└─────────────────────┘
    ↓
┌─────────────────────┐
│   3. HEAD           │ ← ทำนายผลลัพธ์
│   (Detection Head)  │
└─────────────────────┘
    ↓
ผลลัพธ์ (Boxes, Classes, Confidence)
```

### 🧩 ส่วนประกอบสำคัญ

#### 1. **Backbone (กระดูกสันหลัง)**
- **หน้าที่**: ดึงคุณลักษณะจากภาพ
- **เทคโนโลยี**: R-ELAN + Area Attention
- **เปรียบเทียบ**: เหมือน "สมอง" ที่เข้าใจภาพ

```python
# ภายในทำแบบนี้ (simplified)
รูปภาพ (640x640x3)
  ↓ Conv + A2
Feature Map 1 (320x320x64)
  ↓ Conv + A2
Feature Map 2 (160x160x128)
  ↓ Conv + A2
Feature Map 3 (80x80x256)
```

#### 2. **Neck (คอ)**
- **หน้าที่**: รวมข้อมูลจากหลายระดับ
- **เทคโนโลยี**: PAN-FPN
- **ทำไมต้องมี**: วัตถุมีหลายขนาด (เล็ก-ใหญ่)

```python
# ตัวอย่างแนวคิด
Feature เล็ก  → ตรวจจับวัตถุเล็ก (เหรียญ, ปากกา)
Feature กลาง → ตรวจจับวัตถุกลาง (คน, แมว)
Feature ใหญ่ → ตรวจจับวัตถุใหญ่ (รถ, ตึก)
```

#### 3. **Head (หัว)**
- **หน้าที่**: ทำนายผลลัพธ์สุดท้าย
- **Output**:
  - Bounding Box (x, y, w, h)
  - Class (ประเภทวัตถุ)
  - Confidence (ความมั่นใจ)

### 📐 Input & Output

```python
# Input
Image: 640 x 640 pixels (RGB)

# Output (สำหรับแต่ละวัตถุ)
{
    'box': [x1, y1, x2, y2],      # ตำแหน่ง
    'class': 'person',             # ประเภท
    'confidence': 0.95             # ความมั่นใจ 95%
}
```

---

## 5. ตัวอย่างแรก

### 🎨 ตัวอย่างที่ 1: Hello YOLO12!

```python
from ultralytics import YOLO

# 1. โหลดโมเดล
model = YOLO('yolo12n.pt')  # n = nano (เล็กที่สุด)

# 2. ตรวจจับวัตถุ
results = model('path/to/image.jpg')

# 3. แสดงผลลัพธ์
results[0].show()  # แสดงภาพพร้อมกรอบ
```

**เพียง 3 บรรทัด!** 🎉

### 📸 ตัวอย่างที่ 2: ตรวจจับจากหลายภาพ

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# ตรวจจับจากหลายภาพพร้อมกัน
images = ['image1.jpg', 'image2.jpg', 'image3.jpg']
results = model(images)

# ประมวลผลแต่ละภาพ
for i, r in enumerate(results):
    print(f"📷 ภาพที่ {i+1}: พบ {len(r.boxes)} วัตถุ")
    r.save(f'result_{i}.jpg')  # บันทึกผลลัพธ์
```

### 🎥 ตัวอย่างที่ 3: ตรวจจับจากวิดีโอ

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# ตรวจจับจากวิดีโอ
results = model('video.mp4', save=True, conf=0.5)

# ผลลัพธ์จะบันทึกอัตโนมัติ
print("✅ เสร็จแล้ว! ดูผลลัพธ์ที่ runs/detect/predict/")
```

### 📹 ตัวอย่างที่ 4: Real-time จาก Webcam

```python
from ultralytics import YOLO
import cv2

model = YOLO('yolo12n.pt')

# เปิด webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ตรวจจับ
    results = model(frame, verbose=False)

    # แสดงผล
    annotated = results[0].plot()
    cv2.imshow('YOLO12 Real-time', annotated)

    # กด 'q' เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 🎯 ตัวอย่างที่ 5: ตรวจจับเฉพาะวัตถุบางประเภท

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# ตรวจจับเฉพาะ คน (class 0)
results = model('image.jpg', classes=[0])

# หรือตรวจจับ คน + รถ (class 0, 2)
results = model('image.jpg', classes=[0, 2])

# แสดงผลลัพธ์
for r in results:
    print(f"พบคน: {r.boxes.cls.tolist().count(0)} คน")
    print(f"พบรถ: {r.boxes.cls.tolist().count(2)} คัน")
```

### 🎨 ตัวอย่างที่ 6: ปรับแต่งการแสดงผล

```python
from ultralytics import YOLO
import cv2

model = YOLO('yolo12n.pt')
results = model('image.jpg')

# วาดกรอบด้วยตัวเอง
img = cv2.imread('image.jpg')

for r in results:
    boxes = r.boxes
    for box in boxes:
        # ดึงข้อมูล
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = f'{model.names[cls]} {conf:.2f}'

        # วาดกรอบสีเขียว
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # เขียน label
        cv2.putText(img, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2)

# บันทึกและแสดง
cv2.imwrite('custom_result.jpg', img)
cv2.imshow('Custom Detection', img)
cv2.waitKey(0)
```

---

## 6. เข้าใจผลลัพธ์

### 📊 โครงสร้างของ Results

```python
results = model('image.jpg')
r = results[0]  # ผลลัพธ์ของภาพแรก

# สิ่งที่อยู่ใน r:
r.boxes      # ข้อมูลของกรอบทั้งหมด
r.names      # ชื่อ class ทั้งหมด
r.path       # path ของภาพ
r.orig_img   # ภาพต้นฉบับ
r.orig_shape # ขนาดภาพต้นฉบับ
```

### 🎯 ทำงานกับ Boxes

```python
boxes = r.boxes

# ข้อมูลสำคัญ
boxes.xyxy   # ตำแหน่ง [x1, y1, x2, y2]
boxes.xywh   # ตำแหน่ง [center_x, center_y, width, height]
boxes.conf   # ความมั่นใจ (0-1)
boxes.cls    # class id
boxes.data   # ข้อมูลทั้งหมดรวมกัน

# ตัวอย่างการใช้งาน
for box in boxes:
    x1, y1, x2, y2 = box.xyxy[0]
    confidence = box.conf[0]
    class_id = int(box.cls[0])
    class_name = r.names[class_id]

    print(f"พบ {class_name} ({confidence:.2f})")
    print(f"ตำแหน่ง: ({x1:.0f}, {y1:.0f}) - ({x2:.0f}, {y2:.0f})")
```

### 📈 ความหมายของ Confidence

```
Confidence = ความมั่นใจว่าตรวจจับถูกต้อง

0.9 - 1.0  → 🟢 มั่นใจมาก (90-100%)
0.7 - 0.9  → 🟡 มั่นใจปานกลาง (70-90%)
0.5 - 0.7  → 🟠 มั่นใจน้อย (50-70%)
0.0 - 0.5  → 🔴 ไม่แน่ใจ (< 50%)
```

**ตั้งค่า confidence threshold:**

```python
# ยอมรับเฉพาะที่มั่นใจ >= 80%
results = model('image.jpg', conf=0.8)
```

### 🎨 วิธีบันทึกและแสดงผล

```python
results = model('image.jpg')

# วิธีที่ 1: แสดงผลทันที
results[0].show()

# วิธีที่ 2: บันทึกเป็นไฟล์
results[0].save('result.jpg')

# วิธีที่ 3: ดึงภาพที่มีกรอบมาใช้
annotated_img = results[0].plot()  # numpy array

# วิธีที่ 4: บันทึกพร้อมกับ labels
results[0].save_txt('labels.txt')  # YOLO format

# วิธีที่ 5: แปลงเป็น JSON
import json
data = results[0].tojson()
with open('result.json', 'w') as f:
    f.write(data)
```

---

## 7. Tips & Tricks

### 💡 เคล็ดลับสำหรับผู้เริ่มต้น

#### 1. **เลือก Model ที่เหมาะสม**

```python
# ทดสอบหรือใช้งานบน Mobile/IoT
model = YOLO('yolo12n.pt')  # เร็วที่สุด

# ใช้งานทั่วไป (แนะนำ)
model = YOLO('yolo12m.pt')  # สมดุล

# ต้องการความแม่นยำสูง
model = YOLO('yolo12x.pt')  # แม่นที่สุด
```

#### 2. **ปรับ Confidence Threshold**

```python
# Default = 0.25 (ยอมรับทุกอย่าง)
results = model('image.jpg')

# แนะนำสำหรับงานจริง
results = model('image.jpg', conf=0.5)  # กรองของที่ไม่แน่ใจ

# งานที่ต้องการความแม่นยำสูง
results = model('image.jpg', conf=0.8)  # แม่นแต่อาจพลาด
```

#### 3. **ปรับ IOU Threshold (กำจัด overlap)**

```python
# Default = 0.7
results = model('image.jpg', iou=0.7)

# ถ้าวัตถุใกล้กันมาก ลดค่า iou
results = model('image.jpg', iou=0.5)

# ถ้าต้องการกรอบที่แม่นมาก เพิ่ม iou
results = model('image.jpg', iou=0.9)
```

#### 4. **ปรับขนาดภาพ (Image Size)**

```python
# Default = 640 pixels
results = model('image.jpg', imgsz=640)

# เร็วกว่า (แต่อาจแม่นน้อยลง)
results = model('image.jpg', imgsz=416)

# แม่นกว่า (แต่ช้ากว่า)
results = model('image.jpg', imgsz=1280)
```

### 🚀 เพิ่มความเร็ว

```python
# 1. ใช้ Half Precision (FP16)
model = YOLO('yolo12n.pt')
results = model('image.jpg', half=True)  # เร็วขึ้น 2x บน GPU

# 2. Batch Processing
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
results = model(images, batch=3)  # ประมวลผลพร้อมกัน

# 3. ลดขนาดภาพ
results = model('image.jpg', imgsz=416)

# 4. ใช้ Model เล็ก
model = YOLO('yolo12n.pt')  # แทน yolo12x.pt
```

### 🎯 เพิ่มความแม่นยำ

```python
# 1. ใช้ Model ใหญ่
model = YOLO('yolo12x.pt')

# 2. เพิ่มขนาดภาพ
results = model('image.jpg', imgsz=1280)

# 3. ลด Confidence threshold
results = model('image.jpg', conf=0.3)

# 4. ปรับ Augmentation เวลา Train (จะเรียนในบทที่ 2)
```

### 🐛 แก้ปัญหาที่พบบ่อย

#### ปัญหา: ไม่พบวัตถุบางอย่าง

```python
# แก้: ลด confidence threshold
results = model('image.jpg', conf=0.25)  # ลดจาก 0.5 → 0.25
```

#### ปัญหา: ตรวจจับซ้ำหลายกรอบ

```python
# แก้: เพิ่ม IOU threshold
results = model('image.jpg', iou=0.5)  # ลดจาก 0.7 → 0.5
```

#### ปัญหา: ใช้ GPU ไม่ได้

```python
# ตรวจสอบ
import torch
print(torch.cuda.is_available())  # ต้องเป็น True

# บังคับใช้ CPU
results = model('image.jpg', device='cpu')

# บังคับใช้ GPU
results = model('image.jpg', device='0')  # GPU 0
```

#### ปัญหา: หน่วยความจำไม่พอ

```python
# แก้: ใช้ model เล็กลง
model = YOLO('yolo12n.pt')  # แทน yolo12x.pt

# หรือลดขนาดภาพ
results = model('image.jpg', imgsz=416)

# หรือลด batch size
results = model(images, batch=1)
```

---

## 🎓 แบบฝึกหัด

### แบบฝึกหัดที่ 1: ตรวจจับวัตถุจากภาพ

```python
# TODO: โหลด YOLO12 และตรวจจับวัตถุจากภาพของคุณ
from ultralytics import YOLO

# เขียนโค้ดของคุณที่นี่
```

<details>
<summary>💡 คำตอบ</summary>

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')
results = model('your_image.jpg', conf=0.5)
results[0].show()
```
</details>

### แบบฝึกหัดที่ 2: นับจำนวนคนในภาพ

```python
# TODO: ตรวจจับและนับจำนวนคน (class_id = 0)
from ultralytics import YOLO

# เขียนโค้ดของคุณที่นี่
```

<details>
<summary>💡 คำตอบ</summary>

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')
results = model('people.jpg', classes=[0], conf=0.5)

# นับจำนวน
num_people = len(results[0].boxes)
print(f"พบคน {num_people} คน")
```
</details>

### แบบฝึกหัดที่ 3: บันทึกผลลัพธ์เป็น JSON

```python
# TODO: ตรวจจับและบันทึกผลลัพธ์เป็น JSON file
from ultralytics import YOLO

# เขียนโค้ดของคุณที่นี่
```

<details>
<summary>💡 คำตอบ</summary>

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')
results = model('image.jpg')

# บันทึกเป็น JSON
with open('results.json', 'w') as f:
    f.write(results[0].tojson())

print("✅ บันทึกแล้ว!")
```
</details>

---

## 📚 สรุป

ในบทนี้คุณได้เรียนรู้:

- ✅ YOLO12 คืออะไร และทำไมต้องใช้
- ✅ วิธีติดตั้ง YOLO12
- ✅ โครงสร้างพื้นฐานของ YOLO12
- ✅ การใช้งานเบื้องต้น (ภาพ, วิดีโอ, webcam)
- ✅ เข้าใจผลลัพธ์และการตั้งค่า
- ✅ Tips & Tricks สำหรับผู้เริ่มต้น

---

## ➡️ ขั้นต่อไป

พร้อมแล้วใช่ไหม? ไปเรียนต่อ:

- 📘 [บทที่ 2: ระดับกลาง](02-intermediate.md) - Train โมเดลของคุณเอง!
- 💻 [ตัวอย่าง Code](../examples/) - ดูตัวอย่างการใช้งานจริง
- 🎓 [Workshop 1](../workshops/01-mask-detection/) - ฝึกปฏิบัติ!

---

## 📞 ต้องการความช่วยเหลือ?

- 💬 [เปิด Issue](https://github.com/sunsmarterjie/yolov12/issues)
- 📖 [อ่านเอกสารเพิ่มเติม](https://docs.ultralytics.com/models/yolo12/)
- 🎥 [ดู Video Tutorial](https://www.youtube.com/ultralytics)

---

<div align="center">

**🎉 ยินดีด้วย! คุณเรียนรู้พื้นฐาน YOLO12 แล้ว!**

[⬅️ กลับหน้าหลัก](../README.md) | [➡️ บทถัดไป](02-intermediate.md)

</div>
