# 📗 บทที่ 2: ระดับกลาง YOLO12

> Train โมเดลด้วยข้อมูลของคุณเอง และเทคนิคการใช้งานขั้นสูง

---

## 📚 สารบัญ

1. [เตรียมข้อมูลสำหรับ Training](#1-เตรียมข้อมูลสำหรับ-training)
2. [Training โมเดลของคุณเอง](#2-training-โมเดลของคุณเอง)
3. [Fine-tuning และ Transfer Learning](#3-fine-tuning-และ-transfer-learning)
4. [Data Augmentation](#4-data-augmentation)
5. [Hyperparameter Tuning](#5-hyperparameter-tuning)
6. [Validation และ Testing](#6-validation-และ-testing)
7. [Export และ Deployment](#7-export-และ-deployment)
8. [Real-time Detection ขั้นสูง](#8-real-time-detection-ขั้นสูง)

---

## 1. เตรียมข้อมูลสำหรับ Training

### 📁 โครงสร้างข้อมูล (YOLO Format)

```
dataset/
├── images/
│   ├── train/           # ภาพสำหรับ training
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── val/             # ภาพสำหรับ validation
│       ├── img1.jpg
│       └── ...
├── labels/
│   ├── train/           # label ของภาพ training
│   │   ├── img1.txt
│   │   ├── img2.txt
│   │   └── ...
│   └── val/             # label ของภาพ validation
│       ├── img1.txt
│       └── ...
└── data.yaml            # ไฟล์กำหนด dataset
```

### 📝 รูปแบบ Label (YOLO Format)

แต่ละภาพจะมีไฟล์ `.txt` ที่มีชื่อเดียวกัน:

```
# รูปแบบ: class_id center_x center_y width height
# ค่าทั้งหมดเป็น relative (0-1)

0 0.5 0.5 0.3 0.4      # วัตถุที่ 1
1 0.2 0.3 0.1 0.2      # วัตถุที่ 2
0 0.8 0.7 0.15 0.25    # วัตถุที่ 3
```

**ตัวอย่าง:**
```
ภาพขนาด: 640x480 pixels
วัตถุ: class 0 (person)
Box: x=160, y=120, w=100, h=150

# แปลงเป็น YOLO format:
center_x = (160 + 100/2) / 640 = 0.328
center_y = (120 + 150/2) / 480 = 0.406
width = 100 / 640 = 0.156
height = 150 / 480 = 0.312

# ใน label file:
0 0.328 0.406 0.156 0.312
```

### 🗂️ ไฟล์ data.yaml

```yaml
# data.yaml
path: ../dataset  # path ไปยัง dataset
train: images/train  # path ของ training images
val: images/val      # path ของ validation images

# Classes
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: truck

# Number of classes
nc: 6
```

### 🛠️ เครื่องมือสำหรับทำ Label

#### 1. **Roboflow** (แนะนำ - ใช้ออนไลน์ฟรี)
```
1. ไปที่ https://roboflow.com
2. อัพโหลดภาพ
3. ใช้เครื่องมือ label
4. Export เป็น YOLO format
```

#### 2. **LabelImg** (Desktop Application)
```bash
# ติดตั้ง
pip install labelImg

# เปิดใช้งาน
labelImg
```

#### 3. **CVAT** (Online - Open Source)
```
1. ไปที่ https://cvat.org
2. สร้างโปรเจกต์
3. Label ภาพ
4. Export เป็น YOLO format
```

### 🎯 Script แปลง Label format

#### แปลงจาก COCO format → YOLO

```python
import json
from pathlib import Path

def coco_to_yolo(coco_json, output_dir):
    """แปลง COCO format เป็น YOLO format"""

    with open(coco_json) as f:
        data = json.load(f)

    # สร้างโฟลเดอร์ output
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # แปลงแต่ละ annotation
    for img in data['images']:
        img_id = img['id']
        img_name = Path(img['file_name']).stem
        img_w = img['width']
        img_h = img['height']

        # หา annotations ของภาพนี้
        anns = [a for a in data['annotations'] if a['image_id'] == img_id]

        # เขียน label file
        label_file = output_dir / f"{img_name}.txt"
        with open(label_file, 'w') as f:
            for ann in anns:
                # COCO: [x, y, width, height]
                x, y, w, h = ann['bbox']
                cat_id = ann['category_id']

                # แปลงเป็น YOLO format
                x_center = (x + w/2) / img_w
                y_center = (y + h/2) / img_h
                width = w / img_w
                height = h / img_h

                f.write(f"{cat_id} {x_center} {y_center} {width} {height}\n")

# ใช้งาน
coco_to_yolo('annotations.json', 'labels/')
```

#### แปลงจาก Pascal VOC (XML) → YOLO

```python
import xml.etree.ElementTree as ET
from pathlib import Path

def voc_to_yolo(xml_file, output_file, classes):
    """แปลง Pascal VOC format เป็น YOLO format"""

    tree = ET.parse(xml_file)
    root = tree.getroot()

    # ขนาดภาพ
    size = root.find('size')
    img_w = int(size.find('width').text)
    img_h = int(size.find('height').text)

    with open(output_file, 'w') as f:
        for obj in root.findall('object'):
            cls_name = obj.find('name').text
            if cls_name not in classes:
                continue

            cls_id = classes.index(cls_name)
            bbox = obj.find('bndbox')

            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)

            # แปลงเป็น YOLO format
            x_center = ((xmin + xmax) / 2) / img_w
            y_center = ((ymin + ymax) / 2) / img_h
            width = (xmax - xmin) / img_w
            height = (ymax - ymin) / img_h

            f.write(f"{cls_id} {x_center} {y_center} {width} {height}\n")

# ใช้งาน
classes = ['person', 'car', 'dog']
voc_to_yolo('image.xml', 'image.txt', classes)
```

### ✅ ตรวจสอบข้อมูล

```python
from ultralytics import YOLO
import yaml

# โหลด config
with open('data.yaml') as f:
    data = yaml.safe_load(f)

# ตรวจสอบจำนวนภาพและ label
import os
train_imgs = len(os.listdir(f"{data['path']}/{data['train']}"))
train_lbls = len(os.listdir(f"{data['path']}/{data['train']}".replace('images', 'labels')))

print(f"Training images: {train_imgs}")
print(f"Training labels: {train_lbls}")
print(f"Match: {train_imgs == train_lbls}")

# แสดงตัวอย่าง
from ultralytics.utils.plotting import plot_labels

plot_labels(
    labels='dataset/labels/train/',
    names=data['names'],
    save_dir='label_check/'
)
```

---

## 2. Training โมเดลของคุณเอง

### 🚀 การ Train พื้นฐาน

```python
from ultralytics import YOLO

# 1. โหลด pre-trained model
model = YOLO('yolo12n.pt')

# 2. Train
results = model.train(
    data='data.yaml',      # ไฟล์ config
    epochs=100,            # จำนวน epoch
    imgsz=640,             # ขนาดภาพ
    batch=16,              # batch size
    device=0,              # GPU 0 (หรือ 'cpu')
    project='runs/train',  # โฟลเดอร์บันทึก
    name='my_model',       # ชื่อ experiment
)

# 3. Validate
metrics = model.val()

print(f"mAP50: {metrics.box.map50:.3f}")
print(f"mAP50-95: {metrics.box.map:.3f}")
```

### 📊 พารามิเตอร์สำคัญ

```python
model.train(
    # ข้อมูล
    data='data.yaml',           # dataset config
    epochs=100,                 # จำนวนรอบ training

    # ขนาดและ batch
    imgsz=640,                  # ขนาดภาพ (640, 1280, etc.)
    batch=16,                   # batch size (ขึ้นกับ RAM/VRAM)

    # Device
    device=0,                   # GPU id หรือ 'cpu', '0,1,2' (multi-GPU)

    # Optimizer
    optimizer='AdamW',          # SGD, Adam, AdamW
    lr0=0.01,                   # learning rate เริ่มต้น
    lrf=0.01,                   # learning rate สุดท้าย
    momentum=0.937,             # momentum (สำหรับ SGD)
    weight_decay=0.0005,        # L2 regularization

    # Augmentation
    hsv_h=0.015,                # hue augmentation
    hsv_s=0.7,                  # saturation
    hsv_v=0.4,                  # value
    degrees=0.0,                # rotation
    translate=0.1,              # translation
    scale=0.5,                  # scaling
    shear=0.0,                  # shearing
    flipud=0.0,                 # flip up-down
    fliplr=0.5,                 # flip left-right
    mosaic=1.0,                 # mosaic augmentation
    mixup=0.0,                  # mixup augmentation

    # Training settings
    patience=50,                # early stopping patience
    save=True,                  # บันทึก checkpoint
    save_period=10,             # บันทึกทุก n epochs
    workers=8,                  # จำนวน worker threads
    pretrained=True,            # ใช้ pre-trained weights

    # Output
    project='runs/train',       # โฟลเดอร์ project
    name='exp',                 # ชื่อ experiment
    exist_ok=False,             # อนุญาตให้เขียนทับ
    verbose=True,               # แสดงข้อมูลระหว่าง train
)
```

### 💾 Resume Training

```python
# ถ้า training หยุดไปตอนกลาง สามารถ resume ได้

model = YOLO('runs/train/my_model/weights/last.pt')
model.train(resume=True)  # จะ resume จากที่หยุดไว้
```

### 📈 ตัวอย่าง Training บน Custom Dataset

```python
from ultralytics import YOLO

# ตัวอย่าง: Train ตรวจจับหน้ากากอนามัย
model = YOLO('yolo12s.pt')  # ใช้ small model

results = model.train(
    data='mask_data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,

    # ปรับแต่ง learning rate
    lr0=0.01,
    lrf=0.001,

    # เพิ่ม augmentation (เพราะข้อมูลน้อย)
    degrees=15,
    translate=0.2,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,

    # Early stopping
    patience=10,

    # บันทึก
    project='runs/mask_detection',
    name='yolo12s_mask',
)

# ดูผลลัพธ์
print(f"Best mAP: {results.results_dict['metrics/mAP50-95(B)']:.3f}")
```

---

## 3. Fine-tuning และ Transfer Learning

### 🎯 Transfer Learning คืออะไร?

แทนที่จะ train ตั้งแต่ต้น เราใช้ model ที่ train มาแล้วบน COCO dataset (80 classes) แล้วปรับแต่งให้เหมาะกับงานของเรา

**ข้อดี:**
- ✅ ใช้ข้อมูลน้อยกว่า (100-1000 ภาพก็พอ)
- ✅ Train เร็วกว่า (10-50 epochs)
- ✅ แม่นยำกว่าการ train ตั้งแต่ต้น

### 🔄 Fine-tuning Strategies

#### Strategy 1: Freeze Backbone (เหมาะกับข้อมูลน้อย)

```python
from ultralytics import YOLO

model = YOLO('yolo12s.pt')

# Freeze backbone layers (เฉพาะ train head)
for i, (name, param) in enumerate(model.model.named_parameters()):
    if i < 10:  # Freeze 10 layers แรก
        param.requires_grad = False

# Train
results = model.train(
    data='small_dataset.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    lr0=0.001,  # learning rate ต่ำ
)
```

#### Strategy 2: Fine-tune ทั้งหมด (เหมาะกับข้อมูลปานกลาง)

```python
from ultralytics import YOLO

model = YOLO('yolo12m.pt')

results = model.train(
    data='medium_dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    lr0=0.01,    # learning rate ปกติ
    patience=20,
)
```

#### Strategy 3: Two-stage Training (แนะนำ!)

```python
from ultralytics import YOLO

# Stage 1: Freeze backbone, train head
model = YOLO('yolo12m.pt')

# Freeze backbone
for i, (name, param) in enumerate(model.model.named_parameters()):
    if i < 15:
        param.requires_grad = False

# Train head only
results = model.train(
    data='data.yaml',
    epochs=30,
    imgsz=640,
    batch=16,
    lr0=0.01,
    name='stage1',
)

# Stage 2: Unfreeze และ train ทั้งหมด
best_model = YOLO('runs/train/stage1/weights/best.pt')

# Unfreeze all
for param in best_model.model.parameters():
    param.requires_grad = True

# Fine-tune ทั้งหมด
results = best_model.train(
    data='data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    lr0=0.001,  # ลด learning rate
    name='stage2',
)
```

### 🎨 ตัวอย่าง: Fine-tune สำหรับงานเฉพาะทาง

#### ตัวอย่างที่ 1: ตรวจจับความผิดปกติในโรงงาน

```python
from ultralytics import YOLO

# โหลด pre-trained model
model = YOLO('yolo12l.pt')

# ปรับแต่งสำหรับงานโรงงาน (ต้องการความแม่นยำสูง)
results = model.train(
    data='factory_defects.yaml',
    epochs=200,
    imgsz=1280,  # ขนาดใหญ่ขึ้น (เห็นรายละเอียด)
    batch=8,     # batch เล็กลง (เพราะภาพใหญ่)

    # ปรับ augmentation
    degrees=0,        # ไม่หมุนภาพ (มุมมองคงที่)
    translate=0.05,   # เลื่อนน้อย
    scale=0.2,        # zoom น้อย
    flipud=0,         # ไม่พลิกขึ้น-ลง
    fliplr=0.3,       # พลิกซ้าย-ขวานิดหน่อย

    # ปรับ hyperparameters
    lr0=0.005,
    patience=30,

    name='factory_defects',
)
```

#### ตัวอย่างที่ 2: ตรวจจับสัตว์ป่า (น้อยข้อมูล)

```python
from ultralytics import YOLO

model = YOLO('yolo12m.pt')

# ข้อมูลน้อย ต้องใช้ augmentation มาก
results = model.train(
    data='wildlife.yaml',
    epochs=100,
    imgsz=640,
    batch=16,

    # Augmentation เยอะ
    degrees=30,       # หมุนได้เยอะ (มุมมองหลากหลาย)
    translate=0.2,
    scale=0.9,        # zoom ได้เยอะ (ระยะไกล-ใกล้)
    flipud=0.1,
    fliplr=0.5,
    mosaic=1.0,       # ใช้ mosaic
    mixup=0.15,       # ใช้ mixup

    # ปรับสี (แสงต่างกัน)
    hsv_h=0.03,
    hsv_s=0.7,
    hsv_v=0.4,

    lr0=0.01,
    patience=20,

    name='wildlife_detection',
)
```

---

## 4. Data Augmentation

### 🎨 เทคนิค Augmentation ใน YOLO12

Data Augmentation ช่วยเพิ่มความหลากหลายของข้อมูล ทำให้โมเดลแม่นยำขึ้น

#### 1. **Geometric Transformations**

```python
model.train(
    data='data.yaml',

    # การหมุน
    degrees=10.0,          # หมุน ±10 องศา

    # การเลื่อน
    translate=0.1,         # เลื่อน ±10%

    # การย่อ-ขยาย
    scale=0.5,             # zoom 50-150%

    # การเอียง
    shear=2.0,             # เอียง ±2 องศา

    # Perspective
    perspective=0.0001,    # มุมมองเปลี่ยน
)
```

#### 2. **Flipping**

```python
model.train(
    data='data.yaml',

    # พลิกซ้าย-ขวา
    fliplr=0.5,            # 50% chance

    # พลิกขึ้น-ลง
    flipud=0.0,            # ไม่พลิก (ส่วนใหญ่ไม่ควรพลิก)
)
```

#### 3. **Color Augmentation**

```python
model.train(
    data='data.yaml',

    # Hue (สี)
    hsv_h=0.015,           # เปลี่ยนสี ±1.5%

    # Saturation (ความสด)
    hsv_s=0.7,             # ปรับความสด 30-170%

    # Value (ความสว่าง)
    hsv_v=0.4,             # ปรับความสว่าง 60-140%
)
```

#### 4. **Mosaic Augmentation** (ใน YOLO12 🌟)

```python
# รวม 4 ภาพเป็น 1 ภาพ
model.train(
    data='data.yaml',
    mosaic=1.0,            # ใช้ mosaic 100%

    # หยุด mosaic ใน epoch สุดท้าย
    close_mosaic=10,       # หยุด 10 epochs ก่อนจบ
)
```

**ตัวอย่าง Mosaic:**
```
┌─────────┬─────────┐
│  Img 1  │  Img 2  │
│         │         │
├─────────┼─────────┤
│  Img 3  │  Img 4  │
│         │         │
└─────────┴─────────┘
```

#### 5. **MixUp Augmentation**

```python
# ผสมสองภาพเข้าด้วยกัน
model.train(
    data='data.yaml',
    mixup=0.1,             # 10% chance
)
```

#### 6. **Copy-Paste Augmentation**

```python
# คัดลอกวัตถุจากภาพหนึ่งไปอีกภาพหนึ่ง
model.train(
    data='data.yaml',
    copy_paste=0.3,        # 30% chance
)
```

### 🎯 Augmentation สำหรับงานแต่ละประเภท

#### งานที่ต้องการความแม่นยำสูง (โรงงาน, การแพทย์)

```python
model.train(
    data='precision_task.yaml',

    # Augmentation น้อย (รักษารูปทรงเดิม)
    degrees=0,
    translate=0.05,
    scale=0.2,
    fliplr=0.3,
    flipud=0,

    # สีปกติ
    hsv_h=0.01,
    hsv_s=0.3,
    hsv_v=0.2,

    # ไม่ใช้ mosaic/mixup
    mosaic=0,
    mixup=0,
)
```

#### งานที่มีข้อมูลน้อย (สัตว์หายาก, วัตถุพิเศษ)

```python
model.train(
    data='rare_objects.yaml',

    # Augmentation เยอะ (เพิ่มความหลากหลาย)
    degrees=30,
    translate=0.2,
    scale=0.9,
    shear=5,
    fliplr=0.5,
    flipud=0.1,

    # สีหลากหลาย
    hsv_h=0.03,
    hsv_s=0.7,
    hsv_v=0.4,

    # ใช้ทุกเทคนิค
    mosaic=1.0,
    mixup=0.15,
    copy_paste=0.3,
)
```

#### งานทั่วไป (แนะนำ)

```python
model.train(
    data='general_task.yaml',

    # Augmentation ปานกลาง
    degrees=15,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    flipud=0,

    # สีปานกลาง
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,

    # ใช้ mosaic
    mosaic=1.0,
    mixup=0,
)
```

---

## 5. Hyperparameter Tuning

### 🔧 การปรับ Hyperparameters

YOLO12 มีเครื่องมือช่วยหา hyperparameters ที่ดีที่สุดอัตโนมัติ!

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Auto-tune hyperparameters
results = model.tune(
    data='data.yaml',
    epochs=30,            # epochs สำหรับแต่ละ trial
    iterations=300,       # จำนวน trial (ยิ่งมากยิ่งดี)
    optimizer='AdamW',
    plots=True,
    save=True,
    val=True,
)

# ผลลัพธ์จะบันทึกใน runs/tune/
```

### 📊 Parameters สำคัญที่ควรปรับ

#### 1. **Learning Rate**

```python
# ทดลองหลาย learning rate
learning_rates = [0.001, 0.005, 0.01, 0.05]

for lr in learning_rates:
    model = YOLO('yolo12n.pt')
    results = model.train(
        data='data.yaml',
        epochs=50,
        lr0=lr,
        name=f'lr_{lr}',
    )
```

**คำแนะนำ:**
- ข้อมูลน้อย → `lr0=0.001-0.005`
- ข้อมูลปานกลาง → `lr0=0.01` (default)
- ข้อมูลเยอะ → `lr0=0.01-0.05`

#### 2. **Batch Size**

```python
# ขึ้นกับ VRAM ที่มี
batch_sizes = {
    'YOLO12n': 64,   # GPU 6GB+
    'YOLO12s': 32,   # GPU 8GB+
    'YOLO12m': 16,   # GPU 12GB+
    'YOLO12l': 8,    # GPU 16GB+
    'YOLO12x': 4,    # GPU 24GB+
}

# Batch size ใหญ่ = training เสถียรกว่า แต่ใช้หน่วยความจำมาก
```

**Tips:**
- ถ้า out of memory → ลด batch size
- ถ้า training ไม่เสถียร → เพิ่ม batch size

#### 3. **Image Size**

```python
# ทดลองขนาดภาพต่างๆ
img_sizes = [416, 640, 1280]

for imgsz in img_sizes:
    model = YOLO('yolo12n.pt')
    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=imgsz,
        name=f'imgsz_{imgsz}',
    )
```

**คำแนะนำ:**
- วัตถุเล็ก → `imgsz=1280` หรือมากกว่า
- วัตถุกลาง → `imgsz=640` (default)
- วัตถุใหญ่ → `imgsz=416-640`

---

## 6. Validation และ Testing

### ✅ Validate โมเดล

```python
from ultralytics import YOLO

# โหลดโมเดลที่ train แล้ว
model = YOLO('runs/train/my_model/weights/best.pt')

# Validate
metrics = model.val(
    data='data.yaml',
    split='val',          # หรือ 'test'
    batch=16,
    imgsz=640,
    conf=0.25,
    iou=0.6,
    plots=True,           # สร้างกราฟ
)

# ดูผลลัพธ์
print(f"mAP50-95: {metrics.box.map:.3f}")
print(f"mAP50: {metrics.box.map50:.3f}")
print(f"mAP75: {metrics.box.map75:.3f}")

# Per-class metrics
for i, name in enumerate(metrics.names.values()):
    print(f"{name}: {metrics.box.maps[i]:.3f}")
```

### 📊 เข้าใจ Metrics

```
Precision = TP / (TP + FP)
  → ในที่ตรวจจับได้ กี่เปอร์เซ็นต์ที่ถูก

Recall = TP / (TP + FN)
  → ในทั้งหมดที่มี ตรวจจับได้กี่เปอร์เซ็นต์

mAP (mean Average Precision)
  → ค่าเฉลี่ยของ Precision ที่ Recall ต่างๆ

F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
  → ค่าที่สมดุลระหว่าง Precision และ Recall
```

**ตัวอย่าง:**
```
ภาพมีคน 10 คน
ตรวจจับได้ 8 คน (ถูก 7, ผิด 1)

Recall = 7/10 = 0.7 (เจอได้ 70%)
Precision = 7/8 = 0.875 (ถูก 87.5%)
F1 = 2*(0.7*0.875)/(0.7+0.875) = 0.778
```

### 🎯 ทดสอบกับข้อมูลจริง

```python
from ultralytics import YOLO
import cv2
from pathlib import Path

model = YOLO('best.pt')

# ทดสอบกับภาพใหม่
test_dir = Path('test_images/')
results = model(test_dir, conf=0.5)

# วิเคราะห์ผลลัพธ์
total_predictions = 0
for r in results:
    total_predictions += len(r.boxes)
    r.save(save_dir='test_results/')

print(f"Total predictions: {total_predictions}")
print(f"Average per image: {total_predictions/len(results):.1f}")
```

### 📈 วิเคราะห์ Errors

```python
# หา False Positives และ False Negatives
from ultralytics.utils.metrics import ConfusionMatrix

# สร้าง confusion matrix
cm = ConfusionMatrix(nc=len(model.names))

for r in results:
    cm.process_batch(
        detections=r.boxes.data,
        labels=ground_truth_labels,
    )

# Plot confusion matrix
cm.plot(save_dir='analysis/', names=model.names)
```

---

## 7. Export และ Deployment

### 📦 Export โมเดลในรูปแบบต่างๆ

YOLO12 สามารถ export เป็นหลายรูปแบบ เพื่อใช้ในแพลตฟอร์มต่างๆ

```python
from ultralytics import YOLO

model = YOLO('best.pt')

# 1. ONNX (แนะนำ - ใช้ได้กับหลายแพลตฟอร์ม)
model.export(format='onnx')

# 2. TorchScript
model.export(format='torchscript')

# 3. TensorFlow
model.export(format='saved_model')  # SavedModel
model.export(format='pb')           # GraphDef
model.export(format='tflite')       # TFLite (Mobile)

# 4. TensorRT (NVIDIA GPU)
model.export(format='engine')       # เร็วที่สุดบน NVIDIA

# 5. CoreML (Apple)
model.export(format='coreml')       # iOS/Mac

# 6. OpenVINO (Intel)
model.export(format='openvino')     # Intel CPU/GPU
```

### 🚀 Deploy บนแพลตฟอร์มต่างๆ

#### 1. **Python Application**

```python
# ใช้ .pt โดยตรง (ง่ายที่สุด)
from ultralytics import YOLO

model = YOLO('best.pt')
results = model('image.jpg')
```

#### 2. **ONNX Runtime (Cross-platform)**

```python
import onnxruntime as ort
import numpy as np
import cv2

# โหลดโมเดล ONNX
session = ort.InferenceSession('best.onnx')

# เตรียมภาพ
img = cv2.imread('image.jpg')
img = cv2.resize(img, (640, 640))
img = img.transpose(2, 0, 1)  # HWC to CHW
img = img.astype(np.float32) / 255.0
img = np.expand_dims(img, axis=0)

# Inference
outputs = session.run(None, {'images': img})
```

#### 3. **Web Application (Flask)**

```python
from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)
model = YOLO('best.pt')

@app.route('/predict', methods=['POST'])
def predict():
    # รับภาพจาก request
    file = request.files['image']
    img = cv2.imdecode(
        np.frombuffer(file.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    # Inference
    results = model(img)

    # แปลงเป็น JSON
    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                'class': model.names[int(box.cls)],
                'confidence': float(box.conf),
                'bbox': box.xyxy[0].tolist()
            })

    return jsonify({'detections': detections})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

#### 4. **Mobile (TFLite - Android/iOS)**

```python
# Export to TFLite
model = YOLO('best.pt')
model.export(format='tflite', imgsz=320)  # ขนาดเล็กสำหรับ mobile

# ใช้ใน Android/iOS ผ่าน TensorFlow Lite
```

#### 5. **Edge Devices (Raspberry Pi, Jetson)**

```python
# สำหรับ Raspberry Pi / Jetson Nano
# ใช้ .pt โดยตรง แต่เลือก model เล็ก

from ultralytics import YOLO

model = YOLO('yolo12n.pt')  # Nano version
results = model('image.jpg', imgsz=416, half=True)
```

#### 6. **Docker Container**

```dockerfile
# Dockerfile
FROM ultralytics/ultralytics:latest

WORKDIR /app

COPY best.pt /app/
COPY app.py /app/

RUN pip install flask

EXPOSE 5000

CMD ["python", "app.py"]
```

```bash
# Build และ Run
docker build -t yolo12-api .
docker run -p 5000:5000 yolo12-api
```

---

## 8. Real-time Detection ขั้นสูง

### 📹 Multi-threading สำหรับ Video

```python
from ultralytics import YOLO
import cv2
from threading import Thread
from queue import Queue

class VideoProcessor:
    def __init__(self, model_path, source=0):
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(source)
        self.frame_queue = Queue(maxsize=10)
        self.result_queue = Queue(maxsize=10)
        self.stopped = False

    def start(self):
        Thread(target=self.capture, daemon=True).start()
        Thread(target=self.process, daemon=True).start()
        return self

    def capture(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                break
            if not self.frame_queue.full():
                self.frame_queue.put(frame)

    def process(self):
        while not self.stopped:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                results = self.model(frame, verbose=False)
                self.result_queue.put((frame, results))

    def read(self):
        return self.result_queue.get() if not self.result_queue.empty() else (None, None)

    def stop(self):
        self.stopped = True
        self.cap.release()

# ใช้งาน
processor = VideoProcessor('yolo12n.pt', source=0)
processor.start()

while True:
    frame, results = processor.read()
    if frame is not None:
        annotated = results[0].plot()
        cv2.imshow('YOLO12', annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

processor.stop()
cv2.destroyAllWindows()
```

### 🎯 Object Tracking

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Track objects across frames
results = model.track(
    source='video.mp4',
    tracker='botsort.yaml',  # หรือ bytetrack.yaml
    conf=0.5,
    iou=0.5,
    show=True,
    save=True,
)

# แต่ละวัตถุจะมี ID ติดตัว
for r in results:
    if r.boxes.id is not None:
        track_ids = r.boxes.id.int().cpu().tolist()
        print(f"Tracking IDs: {track_ids}")
```

### 📊 นับจำนวนวัตถุที่ผ่าน Line

```python
from ultralytics import YOLO
from collections import defaultdict
import cv2

model = YOLO('yolo12n.pt')
cap = cv2.VideoCapture('traffic.mp4')

# กำหนดเส้นนับ (y-coordinate)
LINE_Y = 400

# เก็บตำแหน่งของแต่ละ object
track_history = defaultdict(list)
crossed_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Track objects
    results = model.track(frame, persist=True, verbose=False)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            center_y = (y1 + y2) / 2

            # เก็บ history
            track_history[track_id].append(center_y)

            # เช็คว่าข้ามเส้นหรือยัง
            if len(track_history[track_id]) >= 2:
                prev_y = track_history[track_id][-2]
                curr_y = track_history[track_id][-1]

                # ข้ามจากบนลงล่าง
                if prev_y < LINE_Y <= curr_y and track_id not in crossed_ids:
                    crossed_ids.add(track_id)

    # วาดเส้นนับ
    cv2.line(frame, (0, LINE_Y), (frame.shape[1], LINE_Y), (0, 255, 0), 2)

    # แสดงจำนวน
    cv2.putText(frame, f'Count: {len(crossed_ids)}',
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow('Counting', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"Total crossed: {len(crossed_ids)}")
```

---

## 🎓 แบบฝึกหัดท้ายบท

### แบบฝึกหัดที่ 1: Train โมเดลของคุณเอง

สร้าง dataset อย่างน้อย 100 ภาพ และ train YOLO12 model

<details>
<summary>💡 Steps</summary>

1. เก็บรูปภาพ 100+ ภาพ
2. Label ด้วย Roboflow หรือ LabelImg
3. Export เป็น YOLO format
4. สร้าง data.yaml
5. Train model
6. Validate และ test

</details>

### แบบฝึกหัดที่ 2: Fine-tune สำหรับงานเฉพาะทาง

เลือกงานหนึ่งงาน และ fine-tune YOLO12 ให้แม่นยำที่สุด

### แบบฝึกหัดที่ 3: Deploy เป็น Web API

สร้าง Flask API และ deploy model ของคุณ

---

## 📚 สรุป

ในบทนี้คุณได้เรียนรู้:

- ✅ เตรียมข้อมูลและ label สำหรับ training
- ✅ Train โมเดลของคุณเอง
- ✅ Fine-tuning และ Transfer Learning
- ✅ Data Augmentation techniques
- ✅ Hyperparameter Tuning
- ✅ Validation และ Testing
- ✅ Export และ Deployment
- ✅ Real-time Detection ขั้นสูง

---

## ➡️ ขั้นต่อไป

- 📘 [บทที่ 3: ระดับสูง](03-advanced.md) - เจาะลึก Architecture!
- 🎓 [Workshop 2](../workshops/02-people-counter/) - นับจำนวนคน
- 💻 [ตัวอย่าง Code](../examples/) - ดูเพิ่มเติม

---

<div align="center">

[⬅️ บทที่ 1](01-basics.md) | [🏠 หน้าหลัก](../README.md) | [➡️ บทที่ 3](03-advanced.md)

</div>
