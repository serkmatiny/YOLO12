# 🎓 Workshop 1: ระบบตรวจจับหน้ากากอนามัย

> สร้างระบบตรวจจับว่าคนใส่หน้ากากหรือไม่ ด้วย YOLO12

---

## 🎯 วัตถุประสงค์

ในโปรเจกต์นี้คุณจะได้เรียนรู้:
- ✅ สร้าง custom dataset
- ✅ Train YOLO12 model
- ✅ สร้างแอพพลิเคชันตรวจจับแบบ real-time
- ✅ Deploy โมเดล

---

## 📦 สิ่งที่ต้องเตรียม

### 1. ติดตั้ง Libraries

```bash
pip install ultralytics opencv-python pillow
```

### 2. เตรียม Dataset

เราจะใช้ dataset ที่มี 3 classes:
- `with_mask`: คนใส่หน้ากาก
- `without_mask`: คนไม่ใส่หน้ากาก
- `mask_incorrect`: คนใส่หน้ากากผิดวิธี

**ดาวน์โหลด dataset:**
- [Kaggle: Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
- หรือสร้างเองจากรูปภาพของคุณ

---

## 🚀 ขั้นตอนการทำ

### Step 1: เตรียม Dataset

```python
# prepare_dataset.py
import os
import shutil
from pathlib import Path
import yaml

def organize_dataset(source_dir, output_dir):
    """จัดระเบียบ dataset เป็น YOLO format"""

    output_dir = Path(output_dir)
    (output_dir / 'images' / 'train').mkdir(parents=True, exist_ok=True)
    (output_dir / 'images' / 'val').mkdir(parents=True, exist_ok=True)
    (output_dir / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    (output_dir / 'labels' / 'val').mkdir(parents=True, exist_ok=True)

    # แบ่ง train/val (80/20)
    # ... (ตามโค้ดตัวอย่างในเอกสาร)

    # สร้าง data.yaml
    data_config = {
        'path': str(output_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {
            0: 'with_mask',
            1: 'without_mask',
            2: 'mask_incorrect'
        },
        'nc': 3
    }

    with open(output_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_config, f)

    print("✅ เตรียม dataset สำเร็จ!")

# รันสคริปต์
organize_dataset('raw_data/', 'mask_dataset/')
```

### Step 2: Train Model

```python
# train.py
from ultralytics import YOLO

# โหลด pre-trained model
model = YOLO('yolo12s.pt')

# Train
results = model.train(
    data='mask_dataset/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,

    # Augmentation (เพราะข้อมูลน้อย)
    degrees=15,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,

    # Hyperparameters
    lr0=0.01,
    lrf=0.001,
    patience=10,

    # Output
    project='runs/mask_detection',
    name='yolo12s_mask',
)

print(f"✅ Training เสร็จสิ้น!")
print(f"📊 Best mAP: {results.results_dict['metrics/mAP50-95(B)']:.3f}")
```

### Step 3: Validate Model

```python
# validate.py
from ultralytics import YOLO

model = YOLO('runs/mask_detection/yolo12s_mask/weights/best.pt')

# Validate
metrics = model.val()

print(f"mAP50-95: {metrics.box.map:.3f}")
print(f"mAP50: {metrics.box.map50:.3f}")

# Per-class metrics
for i, name in enumerate(metrics.names.values()):
    print(f"{name}: {metrics.box.maps[i]:.3f}")
```

### Step 4: สร้างแอพพลิเคชัน Real-time

```python
# app_realtime.py
from ultralytics import YOLO
import cv2

def main():
    # โหลดโมเดลที่ train แล้ว
    model = YOLO('runs/mask_detection/yolo12s_mask/weights/best.pt')

    # เปิด webcam
    cap = cv2.VideoCapture(0)

    # สีสำหรับแต่ละ class
    colors = {
        'with_mask': (0, 255, 0),        # เขียว
        'without_mask': (0, 0, 255),     # แดง
        'mask_incorrect': (0, 165, 255)  # ส้ม
    }

    print("✅ เริ่มตรวจจับ...")
    print("กด 'q' เพื่อออก")

    # สถิติ
    stats = {'with_mask': 0, 'without_mask': 0, 'mask_incorrect': 0}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ตรวจจับ
        results = model(frame, verbose=False, conf=0.5)

        # วาดกรอบ
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # ข้อมูล
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                name = model.names[cls]

                # อัพเดทสถิติ
                stats[name] += 1

                # เลือกสี
                color = colors.get(name, (255, 255, 255))

                # วาดกรอบ
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label
                label = f'{name} {conf:.2f}'
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # แสดงสถิติ
        y_offset = 30
        for status, count in stats.items():
            text = f'{status}: {count}'
            color = colors[status]
            cv2.putText(frame, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y_offset += 35

        # แสดงผล
        cv2.imshow('Mask Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # แสดงสถิติสุดท้าย
    print("\n📊 สถิติทั้งหมด:")
    for status, count in stats.items():
        print(f"  {status}: {count}")

if __name__ == "__main__":
    main()
```

### Step 5: สร้าง Alert System

```python
# app_with_alert.py
from ultralytics import YOLO
import cv2
import pygame
import time

# เปิดเสียงเตือน
pygame.mixer.init()
alert_sound = pygame.mixer.Sound('alert.wav')  # ใส่ไฟล์เสียง

def main():
    model = YOLO('runs/mask_detection/yolo12s_mask/weights/best.pt')
    cap = cv2.VideoCapture(0)

    last_alert_time = 0
    alert_cooldown = 3  # วินาที

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False, conf=0.5)

        # ตรวจสอบว่ามีคนไม่ใส่หน้ากากหรือไม่
        has_no_mask = False

        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                name = model.names[cls]

                # วาดกรอบ
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                if name == 'without_mask':
                    has_no_mask = True
                    color = (0, 0, 255)  # แดง
                elif name == 'mask_incorrect':
                    color = (0, 165, 255)  # ส้ม
                else:
                    color = (0, 255, 0)  # เขียว

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f'{name} {conf:.2f}'
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # เตือนถ้าเจอคนไม่ใส่หน้ากาก
        current_time = time.time()
        if has_no_mask and (current_time - last_alert_time) > alert_cooldown:
            # เล่นเสียงเตือน
            alert_sound.play()

            # แสดงข้อความเตือน
            cv2.putText(frame, '⚠️ กรุณาใส่หน้ากาก!', (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

            last_alert_time = current_time

        cv2.imshow('Mask Detection with Alert', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
```

---

## 📊 ผลลัพธ์ที่คาดหวัง

- **Training Time**: ~2-3 ชั่วโมงบน GPU T4
- **mAP50-95**: ~0.70-0.80 (ขึ้นกับคุณภาพข้อมูล)
- **FPS**: ~30-60 FPS บน GPU, ~10-20 FPS บน CPU

---

## 🎯 Challenge (ท้าทาย)

1. เพิ่ม class ใหม่: `face_shield` (หน้ากากกระบัง)
2. เพิ่มฟีเจอร์นับจำนวนคนที่ใส่/ไม่ใส่หน้ากาก
3. บันทึก log ว่าเมื่อไรมีคนไม่ใส่หน้ากาก
4. สร้าง dashboard แสดงสถิติแบบ real-time

---

## 💡 Tips

1. **ข้อมูลน้อย**: ใช้ augmentation มากๆ
2. **แสงไม่พอ**: เพิ่ม hsv_v augmentation
3. **หน้ากากหลายสี**: เพิ่มความหลากหลายของข้อมูล
4. **มุมมองต่างกัน**: เก็บรูปจากหลายมุม

---

## 📚 เอกสารเพิ่มเติม

- [YOLO12 Training Guide](../../docs/02-intermediate.md)
- [Data Augmentation Tips](../../docs/02-intermediate.md#4-data-augmentation)
- [Roboflow Dataset](https://universe.roboflow.com/joseph-nelson/mask-wearing)

---

## ✅ Checklist

- [ ] เตรียม dataset (100+ ภาพ)
- [ ] Train model (50 epochs)
- [ ] Validate (mAP > 0.7)
- [ ] ทดสอบกับภาพจริง
- [ ] สร้างแอพ real-time
- [ ] เพิ่ม alert system

---

<div align="center">

**🎉 สนุกกับการเรียนรู้!**

[⬅️ กลับหน้าหลัก](../../README.md) | [➡️ Workshop ถัดไป](../02_people_counter/)

</div>
