# 💻 ตัวอย่าง Code YOLO12

> ตัวอย่างการใช้งาน YOLO12 แบบต่างๆ พร้อมอธิบายโค้ด

---

## 📂 รายการตัวอย่าง

### 🔰 พื้นฐาน

1. **[01_basic_detection.py](01_basic_detection.py)**
   - ตรวจจับวัตถุจากภาพ
   - แสดงและบันทึกผลลัพธ์
   - **Level**: Beginner

2. **[02_webcam_detection.py](02_webcam_detection.py)**
   - ตรวจจับแบบ real-time จาก webcam
   - บันทึกภาพและวิดีโอ
   - คำนวณ FPS
   - **Level**: Beginner

3. **[03_object_counter.py](03_object_counter.py)**
   - นับจำนวนวัตถุแต่ละประเภท
   - สร้างกราฟและสถิติ
   - วิเคราะห์วิดีโอ
   - **Level**: Intermediate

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

## 🎯 แนะนำการเรียนรู้

1. **เริ่มจาก**: `01_basic_detection.py`
2. **ต่อด้วย**: `02_webcam_detection.py`
3. **ขั้นสูง**: `03_object_counter.py`

---

## 💡 Tips

- เปลี่ยน `yolo12n.pt` เป็น `yolo12s.pt`, `yolo12m.pt` เพื่อความแม่นยำมากขึ้น
- ปรับ `conf` threshold (0.1-0.9) ตามความเหมาะสม
- ใช้ `device='0'` เพื่อใช้ GPU (เร็วกว่า)

---

## 📚 เอกสารเพิ่มเติม

- [บทที่ 1: พื้นฐาน](../docs/01-basics.md)
- [บทที่ 2: ระดับกลาง](../docs/02-intermediate.md)
- [Workshops](../workshops/)

---

<div align="center">

[⬅️ กลับหน้าหลัก](../README.md) | [🎓 ดู Workshops](../workshops/)

</div>
