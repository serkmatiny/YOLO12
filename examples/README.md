# 💻 ตัวอย่าง Code YOLO12

> ตัวอย่างการใช้งาน YOLO12 แบบครบถ้วน พร้อมอธิบายโค้ด

---

## 📂 รายการตัวอย่าง (10 ตัวอย่าง)

### 🔰 พื้นฐาน (Beginner)

1. **[01_basic_detection.py](01_basic_detection.py)**
   - ตรวจจับวัตถุจากภาพ
   - แสดงและบันทึกผลลัพธ์
   - เข้าใจ Results object
   - **Level**: ⭐ Beginner

2. **[02_webcam_detection.py](02_webcam_detection.py)**
   - ตรวจจับแบบ real-time จาก webcam
   - บันทึกภาพและวิดีโอ
   - คำนวณ FPS
   - **Level**: ⭐ Beginner

3. **[03_object_counter.py](03_object_counter.py)**
   - นับจำนวนวัตถุแต่ละประเภท
   - สร้างกราฟและสถิติ
   - วิเคราะห์วิดีโอ
   - **Level**: ⭐⭐ Intermediate

### 🎨 ระดับกลาง (Intermediate)

4. **[04_custom_training.py](04_custom_training.py)**
   - Train โมเดลด้วยข้อมูลของคุณเอง
   - เตรียม dataset
   - Validate และ test
   - Export โมเดล
   - **Level**: ⭐⭐ Intermediate

5. **[05_video_analysis.py](05_video_analysis.py)**
   - วิเคราะห์วิดีโอแบบละเอียด
   - สร้าง heatmap
   - บันทึกสถิติ
   - สร้างรายงาน
   - **Level**: ⭐⭐ Intermediate

6. **[06_ensemble_detection.py](06_ensemble_detection.py)**
   - ใช้หลายโมเดลร่วมกัน
   - Voting mechanism
   - เพิ่มความแม่นยำ
   - Reduce false positives
   - **Level**: ⭐⭐⭐ Advanced

### 🚀 ขั้นสูง (Advanced)

7. **[07_pose_estimation.py](07_pose_estimation.py)**
   - ตรวจจับท่าทาง (Pose Estimation)
   - วิเคราะห์ท่าทาง
   - นับการออกกำลังกาย (Push-ups)
   - ตรวจจับท่าโยคะ
   - **Level**: ⭐⭐⭐ Advanced

8. **[08_segmentation.py](08_segmentation.py)**
   - Instance Segmentation
   - สร้าง mask
   - Crop วัตถุออกมา
   - นับพื้นที่
   - **Level**: ⭐⭐⭐ Advanced

9. **[09_model_comparison.py](09_model_comparison.py)**
   - เปรียบเทียบโมเดล YOLO12 รุ่นต่างๆ
   - วัด performance (speed, accuracy)
   - สร้างรายงานเปรียบเทียบ
   - เลือกโมเดลที่เหมาะสม
   - **Level**: ⭐⭐⭐ Advanced

10. **[10_production_deployment.py](10_production_deployment.py)**
    - Production-ready API server
    - FastAPI + Docker
    - Monitoring และ logging
    - Error handling
    - **Level**: ⭐⭐⭐⭐ Expert

---

## 🚀 วิธีใช้งาน

### ติดตั้ง Dependencies

```bash
pip install ultralytics opencv-python matplotlib
```

### รันตัวอย่าง

```bash
# ตัวอย่างที่ 1
python examples/01_basic_detection.py

# ตัวอย่างที่ 2 (ต้องมี webcam)
python examples/02_webcam_detection.py

# ตัวอย่างที่ 3
python examples/03_object_counter.py
```

---

## 📝 โครงสร้างโค้ด

แต่ละตัวอย่างมีโครงสร้างที่ชัดเจน:

```python
# 1. Import libraries
from ultralytics import YOLO
import cv2

# 2. โหลดโมเดล
model = YOLO('yolo12n.pt')

# 3. ตรวจจับ
results = model('image.jpg')

# 4. ประมวลผลลัพธ์
for r in results:
    # วิเคราะห์ข้อมูล
    pass

# 5. แสดง/บันทึกผล
results[0].show()
```

---

## 🗺️ เส้นทางการเรียนรู้

### สำหรับมือใหม่ (1-2 วัน)
1. ️⭐ `01_basic_detection.py` - เริ่มที่นี่!
2. ⭐ `02_webcam_detection.py` - ลองใช้กับ webcam
3. ⭐⭐ `03_object_counter.py` - นับวัตถุ

### สำหรับระดับกลาง (1 สัปดาห์)
4. ⭐⭐ `04_custom_training.py` - Train เอง
5. ⭐⭐ `05_video_analysis.py` - วิเคราะห์วิดีโอ
6. ⭐⭐⭐ `06_ensemble_detection.py` - เทคนิคขั้นสูง

### สำหรับขั้นสูง (2-3 สัปดาห์)
7. ⭐⭐⭐ `07_pose_estimation.py` - Pose detection
8. ⭐⭐⭐ `08_segmentation.py` - Segmentation
9. ⭐⭐⭐ `09_model_comparison.py` - เปรียบเทียบโมเดล
10. ⭐⭐⭐⭐ `10_production_deployment.py` - Production API

---

## 📊 สรุปตัวอย่างทั้งหมด

| # | ชื่อ | ความยาก | เวลา | คำอธิบาย |
|---|------|---------|------|----------|
| 01 | Basic Detection | ⭐ | 15 นาที | พื้นฐานการใช้งาน |
| 02 | Webcam Detection | ⭐ | 20 นาที | Real-time detection |
| 03 | Object Counter | ⭐⭐ | 30 นาที | นับและวิเคราะห์ |
| 04 | Custom Training | ⭐⭐ | 2-3 ชม. | Train โมเดลเอง |
| 05 | Video Analysis | ⭐⭐ | 1 ชม. | วิเคราะห์เชิงลึก |
| 06 | Ensemble | ⭐⭐⭐ | 45 นาที | Multi-model |
| 07 | Pose Estimation | ⭐⭐⭐ | 1 ชม. | ตรวจจับท่าทาง |
| 08 | Segmentation | ⭐⭐⭐ | 45 นาที | แบ่งส่วนวัตถุ |
| 09 | Comparison | ⭐⭐⭐ | 2 ชม. | เปรียบเทียบโมเดล |
| 10 | Production API | ⭐⭐⭐⭐ | 3 ชม. | Deploy จริง |

---

## 💡 Tips สำคัญ

### เลือก Model
```python
# เร็ว แต่แม่นน้อย
model = YOLO('yolo12n.pt')

# สมดุล (แนะนำ)
model = YOLO('yolo12m.pt')

# แม่นสุด แต่ช้า
model = YOLO('yolo12x.pt')
```

### ปรับ Threshold
```python
# เจอของน้อย → ลด conf
results = model('img.jpg', conf=0.25)

# เจอของมาก (false positives) → เพิ่ม conf
results = model('img.jpg', conf=0.7)
```

### เพิ่มความเร็ว
```python
# ใช้ GPU
results = model('img.jpg', device=0)

# ใช้ FP16
results = model('img.jpg', half=True)

# ลดขนาดภาพ
results = model('img.jpg', imgsz=416)
```

---

## 🎯 Use Cases พร้อมตัวอย่าง

| Use Case | ตัวอย่าง | Workshop |
|----------|----------|----------|
| 🏭 โรงงาน | 04, 09 | [Workshop 4](../workshops/04_anomaly_detection/) |
| 👥 นับคน | 03, 05 | [Workshop 2](../workshops/02_people_counter/) |
| 😷 หน้ากาก | 04 | [Workshop 1](../workshops/01_mask_detection/) |
| 📏 ระยะห่าง | 05 | [Workshop 3](../workshops/03_social_distancing/) |
| 🏃 กีฬา | 07 | - |
| 🚗 จราจร | 03, 05 | - |
| 🛒 ร้านค้า | 03 | - |
| 📹 เฝ้าระวัง | 02, 05 | - |

---

## 📚 เอกสารเพิ่มเติม

- [บทที่ 1: พื้นฐาน](../docs/01-basics.md)
- [บทที่ 2: ระดับกลาง](../docs/02-intermediate.md)
- [Workshops](../workshops/)

---

<div align="center">

[⬅️ กลับหน้าหลัก](../README.md) | [🎓 ดู Workshops](../workshops/)

</div>
