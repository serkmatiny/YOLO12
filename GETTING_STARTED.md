# 🚀 เริ่มต้นใช้งาน YOLO12

> คู่มือเริ่มต้นอย่างรวดเร็วสำหรับ YOLO12

---

## ⚡ Quick Start (5 นาที)

### 1. ติดตั้ง

```bash
pip install ultralytics
```

### 2. ใช้งานทันที

```python
from ultralytics import YOLO

# โหลดโมเดล
model = YOLO('yolo12n.pt')

# ตรวจจับวัตถุ
results = model('image.jpg')

# แสดงผลลัพธ์
results[0].show()
```

**เพียง 3 บรรทัด!** 🎉

---

## 📚 เส้นทางการเรียนรู้

### ระดับ 1: มือใหม่ (1-2 วัน)

**เป้าหมาย**: ใช้ YOLO12 ตรวจจับวัตถุได้

1. อ่าน [README.md](README.md) ภาพรวม
2. เรียน [บทที่ 1: พื้นฐาน](docs/01-basics.md)
3. ลองรัน [ตัวอย่าง 1-2](examples/)

**ตรวจสอบความเข้าใจ**:
- [ ] ติดตั้ง YOLO12 ได้
- [ ] ตรวจจับวัตถุจากภาพได้
- [ ] เข้าใจ confidence และ IoU

### ระดับ 2: กลาง (1 สัปดาห์)

**เป้าหมาย**: Train โมเดลของตัวเอง

1. เรียน [บทที่ 2: ระดับกลาง](docs/02-intermediate.md)
2. ทำ [Workshop 1: Mask Detection](workshops/01_mask_detection/)
3. ลองรัน [ตัวอย่าง 3](examples/03_object_counter.py)

**ตรวจสอบความเข้าใจ**:
- [ ] เตรียม dataset ได้
- [ ] Train model ได้
- [ ] Validate และ test ได้

### ระดับ 3: สูง (2-3 สัปดาห์)

**เป้าหมาย**: ปรับแต่งและ optimize โมเดล

1. เรียน [บทที่ 3: ระดับสูง](docs/03-advanced.md)
2. ทำ [Workshop 2: People Counter](workshops/02_people_counter/)
3. ศึกษา Custom Architecture

**ตรวจสอบความเข้าใจ**:
- [ ] เข้าใจสถาปัตยกรรมภายใน
- [ ] ปรับแต่ง hyperparameters ได้
- [ ] Export และ deploy ได้

---

## 🎯 Use Cases

### ฉันต้องการ...

#### 1. ตรวจจับวัตถุจากภาพ
→ ใช้ [ตัวอย่าง 1](examples/01_basic_detection.py)

#### 2. ตรวจจับแบบ Real-time
→ ใช้ [ตัวอย่าง 2](examples/02_webcam_detection.py)

#### 3. นับจำนวนวัตถุ
→ ใช้ [ตัวอย่าง 3](examples/03_object_counter.py)

#### 4. Train โมเดลเอง
→ ทำ [Workshop 1](workshops/01_mask_detection/)

#### 5. Track วัตถุ
→ ทำ [Workshop 2](workshops/02_people_counter/)

---

## 🛠️ การติดตั้งแบบละเอียด

### ติดตั้งบน Windows

```bash
# 1. ติดตั้ง Python 3.10+
# ดาวน์โหลดจาก https://www.python.org/

# 2. ติดตั้ง YOLO12
pip install ultralytics

# 3. (Optional) ติดตั้ง CUDA สำหรับ GPU
# ดาวน์โหลดจาก https://developer.nvidia.com/cuda-downloads
```

### ติดตั้งบน macOS

```bash
# 1. ติดตั้ง Homebrew
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 2. ติดตั้ง Python
brew install python@3.10

# 3. ติดตั้ง YOLO12
pip3 install ultralytics
```

### ติดตั้งบน Linux (Ubuntu)

```bash
# 1. อัพเดทระบบ
sudo apt update && sudo apt upgrade -y

# 2. ติดตั้ง Python และ dependencies
sudo apt install python3-pip python3-dev -y

# 3. ติดตั้ง YOLO12
pip3 install ultralytics

# 4. (Optional) ติดตั้ง CUDA
# ดู https://docs.nvidia.com/cuda/cuda-installation-guide-linux/
```

### ติดตั้งบน Google Colab

```python
# แค่บรรทัดเดียว!
!pip install ultralytics

# ทดสอบ
from ultralytics import YOLO
model = YOLO('yolo12n.pt')
```

### ติดตั้งบน Docker

```bash
# ใช้ image สำเร็จรูป
docker pull ultralytics/ultralytics:latest

# รัน container
docker run -it --gpus all ultralytics/ultralytics:latest
```

---

## 🔧 ตรวจสอบการติดตั้ง

```python
import ultralytics
print(f"Ultralytics version: {ultralytics.__version__}")

import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

from ultralytics import YOLO
model = YOLO('yolo12n.pt')
print("✅ YOLO12 พร้อมใช้งาน!")
```

---

## ❓ คำถามที่พบบ่อย (FAQ)

### Q1: ต้องมี GPU หรือไม่?

**A**: ไม่จำเป็น แต่แนะนำ
- CPU: ใช้ได้ แต่ช้า (~5-10 FPS)
- GPU: เร็วกว่ามาก (~30-60 FPS)

### Q2: ใช้ model ขนาดไหนดี?

**A**: ขึ้นกับอุปกรณ์
- **YOLO12n**: Mobile, IoT, CPU
- **YOLO12s**: Laptop, Edge devices
- **YOLO12m**: Desktop GPU (8GB+)
- **YOLO12l/x**: Production, High-end GPU

### Q3: Train ใช้เวลานานแค่ไหน?

**A**: ขึ้นกับหลายปัจจัย
- Dataset ขนาดเล็ก (100-500 ภาพ): 1-2 ชม.
- Dataset ขนาดกลาง (1k-5k ภาพ): 3-6 ชม.
- Dataset ขนาดใหญ่ (10k+ ภาพ): 12-24 ชม.

### Q4: ต้องการข้อมูลกี่ภาพ?

**A**: ขึ้นกับความซับซ้อน
- Transfer Learning: 100-500 ภาพ
- Fine-tuning: 500-2000 ภาพ
- Train ตั้งแต่ต้น: 5000+ ภาพ

### Q5: แม่นยำแค่ไหน?

**A**: ขึ้นกับหลายปัจจัย
- COCO dataset: mAP 40-54%
- Custom dataset: 60-90% (ขึ้นกับคุณภาพข้อมูล)

---

## 🆘 แก้ปัญหา

### ปัญหา: Import Error

```bash
# แก้: ติดตั้งใหม่
pip uninstall ultralytics
pip install ultralytics --upgrade
```

### ปัญหา: Out of Memory

```python
# แก้: ลด batch size
model.train(data='data.yaml', batch=8)  # ลดจาก 16 → 8
```

### ปัญหา: CUDA not available

```bash
# แก้: ติดตั้ง PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 📞 ขอความช่วยเหลือ

- 📖 [เอกสารฉบับเต็ม](docs/)
- 💻 [ตัวอย่าง Code](examples/)
- 🎓 [Workshops](workshops/)
- 🐛 [Report Issues](https://github.com/sunsmarterjie/yolov12/issues)
- 💬 [Community Forum](https://community.ultralytics.com/)

---

## ➡️ ขั้นต่อไป

เรียบร้อย! ตอนนี้คุณพร้อมแล้ว:

1. ✅ ติดตั้ง YOLO12
2. ✅ เข้าใจพื้นฐาน
3. ✅ รู้เส้นทางการเรียนรู้

**เริ่มต้นเลย!**
- [📘 บทที่ 1: พื้นฐาน](docs/01-basics.md)
- [💻 ตัวอย่าง Code](examples/)
- [🎓 Workshop](workshops/)

---

<div align="center">

**🎉 ยินดีต้อนรับสู่ YOLO12!**

[🏠 กลับหน้าหลัก](README.md)

*สนุกกับการเรียนรู้!* ❤️

</div>
