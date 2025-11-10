# 📚 คู่มือการสอน YOLO12 ฉบับสมบูรณ์ (2025)

> **เรียนรู้ YOLO12 ตั้งแต่พื้นฐานจนถึงระดับสูง ด้วยตัวอย่างที่สนุกและเข้าใจง่าย**

[![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-blue)](https://neurips.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-2502.12524-red)](https://arxiv.org/abs/2502.12524)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 🎯 YOLO12 คืออะไร?

**YOLO12** (You Only Look Once v12) คือโมเดล AI ล่าสุดสำหรับการตรวจจับวัตถุแบบ Real-Time ที่ได้รับการพัฒนาโดยนักวิจัยจาก **University at Buffalo** และ **Chinese Academy of Sciences** เปิดตัวในวันที่ **18 กุมภาพันธ์ 2025** และได้รับการยอมรับใน **NeurIPS 2025**

### 🌟 ทำไมต้อง YOLO12?

- **เร็วที่สุดในปัจจุบัน**: ใช้เวลาแค่ 1.64ms ต่อภาพบน GPU T4
- **แม่นยำกว่าเดิม**: ได้ mAP 40.6% (ดีกว่า YOLOv11 ถึง 1.2%)
- **ใช้งานง่าย**: เรียนรู้ได้ง่าย ใช้ Python แค่ไม่กี่บรรทัด
- **ประหยัดทรัพยากร**: ใช้พารามิเตอร์และพลังงานคำนวณน้อยกว่ารุ่นก่อน

### 💡 เทคโนโลยีสำคัญใน YOLO12

1. **Area Attention (A2)** - ระบบสนใจที่ชาญฉลาด ประมวลผลเร็วขึ้น
2. **R-ELAN** - โครงข่ายที่รวมข้อมูลได้ดีขึ้น
3. **FlashAttention** - ลดการใช้หน่วยความจำลงอย่างมาก
4. **7×7 Separable Convolutions** - ดึงคุณลักษณะออกมาได้ดีกว่าเดิม

---

## 📖 เนื้อหาในคู่มือนี้

### 🌟 เริ่มต้น
- 📖 [บทที่ 0: แนะนำสำหรับมือใหม่](docs/00-introduction.md) - เริ่มต้นที่นี่ถ้าไม่เคยเขียนโปรแกรม!
- 🚀 [Getting Started](GETTING_STARTED.md) - คู่มือติดตั้งและเริ่มต้นใช้งาน
- 🎓 [Tutorial Step-by-Step](tutorials/GETTING_STARTED_TUTORIAL.md) - สอนทีละขั้นตอนสำหรับมือใหม่

### 📚 เอกสารหลัก
- 🔰 [บทที่ 1: พื้นฐาน](docs/01-basics.md) - YOLO คืออะไร, การติดตั้ง, ตัวอย่างแรก
- 🎨 [บทที่ 2: ระดับกลาง](docs/02-intermediate.md) - Train โมเดลเอง, Fine-tuning
- 🚀 [บทที่ 3: ระดับสูง](docs/03-advanced.md) - สถาปัตยกรรมลึก, Optimization

### 🔧 คู่มือเฉพาะทาง
- ❓ [FAQ](docs/FAQ.md) - คำถามที่พบบ่อย
- ⚠️ [Troubleshooting](docs/TROUBLESHOOTING.md) - แก้ปัญหาทุกแบบ
- 💡 [Tips & Tricks](docs/TIPS_AND_TRICKS.md) - 30 เคล็ดลับเด็ด!
- ⚡ [Performance Tuning](docs/PERFORMANCE_TUNING.md) - ปรับจูนให้เร็วสุดๆ
- 📖 [Best Practices](docs/BEST_PRACTICES.md) - แนวทางปฏิบัติที่ดีที่สุด
- 🏆 [Case Studies](docs/CASE_STUDIES.md) - กรณีศึกษาจากงานจริง

### 💻 [ตัวอย่าง Code (10 ตัวอย่าง)](examples/)
- 01: ตรวจจับวัตถุพื้นฐาน ⭐
- 02: Webcam Real-time ⭐
- 03: นับวัตถุและสถิติ ⭐⭐
- 04: Train โมเดลเอง ⭐⭐
- 05: วิเคราะห์วิดีโอ + Heatmap ⭐⭐
- 06: Ensemble Detection ⭐⭐⭐
- 07: Pose Estimation ⭐⭐⭐
- 08: Instance Segmentation ⭐⭐⭐
- 09: Model Comparison ⭐⭐⭐
- 10: Production API ⭐⭐⭐⭐

### 🎓 [Workshops (10 workshops!)](workshops/)

#### 💼 Practical Workshops (1-4)
- **Workshop 1**: ตรวจจับหน้ากากอนามัย 😷
- **Workshop 2**: นับคนในห้อง 👥
- **Workshop 3**: Social Distancing Monitor 📏
- **Workshop 4**: ตรวจจับความผิดปกติในโรงงาน 🏭

#### 🎮 Game Workshops (5-10) - สนุกและเรียนรู้ไปพร้อมกัน!
- **Workshop 5**: เกม Flappy Bird ควบคุมด้วยท่าทาง 🐦
- **Workshop 6**: เกมงู (Snake) ควบคุมด้วยมือ 🐍
- **Workshop 7**: กลองเสมือน (Virtual Drum) 🥁
- **Workshop 8**: Fruit Ninja - สไลด์ผลไม้ด้วยมือ 🍎
- **Workshop 9**: Dance Game (DDR Style) 💃
- **Workshop 10**: AR Basketball - ยิงบาสเก็ตบอล 🏀

---

## ⚡ เริ่มต้นใช้งานด่วน (Quick Start)

### 1. ติดตั้ง

```bash
# ติดตั้งผ่าน pip
pip install ultralytics

# หรือติดตั้งจาก GitHub
git clone https://github.com/sunsmarterjie/yolov12
cd yolov12
pip install -e .
```

### 2. ใช้งานครั้งแรก

```python
from ultralytics import YOLO

# โหลดโมเดล YOLO12
model = YOLO('yolo12n.pt')  # n = nano (เล็กที่สุด, เร็วที่สุด)

# ตรวจจับวัตถุในภาพ
results = model('image.jpg')

# แสดงผลลัพธ์
results[0].show()
```

เพียง 3 บรรทัด! คุณก็สามารถตรวจจับวัตถุได้แล้ว 🎉

---

## 🎯 Model Variants (รุ่นต่างๆ)

YOLO12 มีให้เลือก 5 รุ่น ตามความต้องการ:

| Model | Size | mAP | Speed (ms) | Parameters | Use Case |
|-------|------|-----|-----------|------------|----------|
| **YOLO12n** | Nano | 40.6% | 1.64 | 2.5M | อุปกรณ์ IoT, Mobile |
| **YOLO12s** | Small | 45.8% | 2.8 | 7.1M | Edge Devices |
| **YOLO12m** | Medium | 50.2% | 5.1 | 20.1M | ใช้งานทั่วไป |
| **YOLO12l** | Large | 52.9% | 7.8 | 37.5M | High Accuracy |
| **YOLO12x** | Extra | 54.3% | 11.2 | 57.8M | Production High-End |

**คำแนะนำ**:
- เริ่มต้น → ใช้ **YOLO12n** หรือ **YOLO12s**
- ต้องการความแม่นยำ → ใช้ **YOLO12m** หขือ **YOLO12l**
- งานสำคัญ → ใช้ **YOLO12x**

---

## 🌈 สิ่งที่ YOLO12 ทำได้

### 1. 🎯 Object Detection (ตรวจจับวัตถุ)
```python
model = YOLO('yolo12n.pt')
results = model('street.jpg')
```

### 2. 🎭 Instance Segmentation (แบ่งส่วนวัตถุ)
```python
model = YOLO('yolo12n-seg.pt')
results = model('people.jpg')
```

### 3. 🏃 Pose Estimation (ตรวจจับท่าทาง)
```python
model = YOLO('yolo12n-pose.pt')
results = model('yoga.jpg')
```

### 4. 📐 Oriented Object Detection (OBB - วัตถุหมุน)
```python
model = YOLO('yolo12n-obb.pt')
results = model('aerial.jpg')
```

### 5. 🖼️ Image Classification (จำแนกภาพ)
```python
model = YOLO('yolo12n-cls.pt')
results = model('animals.jpg')
```

---

## 🎨 ตัวอย่างที่สนุกและใช้งานจริง

### 🦸 ตัวอย่างที่ 1: ตรวจจับซุปเปอร์ฮีโร่

```python
from ultralytics import YOLO
import cv2

# โหลดโมเดลและปรับแต่ง
model = YOLO('yolo12n.pt')

# ตรวจจับจากภาพการ์ตูน
results = model('superhero.jpg', conf=0.5)

# วาดกรอบและแสดงผล
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = f'{model.names[cls]} {conf:.2f}'

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

cv2.imshow('Superhero Detection', img)
cv2.waitKey(0)
```

### 🚗 ตัวอย่างที่ 2: นับรถบนถนน

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# ตรวจจับจากวิดีโอ
results = model('traffic.mp4', stream=True)

for r in results:
    # นับจำนวนรถ (class: car=2, truck=7, bus=5)
    vehicles = [box for box in r.boxes if int(box.cls) in [2, 5, 7]]
    print(f"จำนวนรถ: {len(vehicles)} คัน")
```

### 😷 ตัวอย่างที่ 3: ตรวจจับหน้ากากอนามัย

```python
from ultralytics import YOLO

# Train โมเดลเอง
model = YOLO('yolo12n.pt')
model.train(data='mask_dataset.yaml', epochs=50)

# ใช้งาน
results = model('people.jpg')
```

---

## 🎓 เรียนรู้แบบ Step-by-Step

### Level 1: มือใหม่ (Beginner) 🌱
- อ่าน: [บทที่ 1 - พื้นฐาน](docs/01-basics.md)
- ทำ: ตัวอย่างที่ 1-3 ใน [examples/](examples/)
- ฝึก: Workshop 1

### Level 2: ระดับกลาง (Intermediate) 🌿
- อ่าน: [บทที่ 2 - ระดับกลาง](docs/02-intermediate.md)
- ทำ: ตัวอย่างที่ 4-6 ใน [examples/](examples/)
- ฝึก: Workshop 2-3

### Level 3: ขั้นสูง (Advanced) 🌳
- อ่าน: [บทที่ 3 - ระดับสูง](docs/03-advanced.md)
- ทำ: ตัวอย่างที่ 7-10 ใน [examples/](examples/)
- ฝึก: Workshop 4

---

## 🔗 แหล่งข้อมูลเพิ่มเติม

### Official Resources
- 📄 [Paper (arXiv)](https://arxiv.org/abs/2502.12524)
- 💻 [GitHub Repository](https://github.com/sunsmarterjie/yolov12)
- 📚 [Ultralytics Docs](https://docs.ultralytics.com/models/yolo12/)
- 🎥 [Video Tutorials](https://www.youtube.com/ultralytics)

### Community
- 💬 [Discord](https://discord.com/invite/ultralytics)
- 🐦 [Twitter/X](https://twitter.com/ultralytics)
- 📧 [Forum](https://community.ultralytics.com/)

### Learning Resources
- 📖 [LearnOpenCV Tutorial](https://learnopencv.com/yolov12/)
- 🎨 [Roboflow Blog](https://blog.roboflow.com/train-yolov12-model/)
- 📊 [Analytics Vidhya Guide](https://www.analyticsvidhya.com/blog/2025/03/yolo-v12/)

---

## 💪 Performance Comparison

### YOLO12 vs Previous Versions

```
📊 Speed (T4 GPU, ms)
YOLOv10-N: 1.68 ms
YOLOv11-N: 1.65 ms
YOLO12-N:  1.64 ms  ⭐ (เร็วที่สุด!)

📈 Accuracy (mAP)
YOLOv10-N: 38.5%
YOLOv11-N: 39.4%
YOLO12-N:  40.6%   ⭐ (แม่นที่สุด!)

💾 Parameters
YOLOv10-N: 2.7M
YOLOv11-N: 2.6M
YOLO12-N:  2.5M    ⭐ (เบาที่สุด!)
```

---

## 🎮 ทดลองเล่นทันที!

### Google Colab Notebooks
- [🚀 Quick Start Notebook](https://colab.research.google.com/) (Coming Soon)
- [🎨 Custom Training Notebook](https://colab.research.google.com/) (Coming Soon)
- [🎯 Real-time Detection Notebook](https://colab.research.google.com/) (Coming Soon)

### Try Online
- [🌐 Hugging Face Demo](https://huggingface.co/spaces/) (Coming Soon)
- [🎪 Roboflow Universe](https://universe.roboflow.com/computer-vision-rmfqe/yolo12-ljtsq)

---

## 🤝 Contributing

เราต้อนรับการมีส่วนร่วมจากทุกคน! ไม่ว่าจะเป็น:
- 📝 แก้ไขเอกสาร
- 💻 เพิ่มตัวอย่างโค้ด
- 🎓 สร้าง Workshop ใหม่
- 🐛 รายงานข้อผิดพลาด
- ⭐ กด Star โปรเจกต์นี้!

---

## 📜 License

โปรเจกต์นี้เผยแพร่ภายใต้ [MIT License](LICENSE)

---

## 📞 ติดต่อ & สนับสนุน

- 🌟 ถ้าชอบ กรุณา **Star** โปรเจกต์นี้
- 🐛 เจอปัญหา? [เปิด Issue](https://github.com/sunsmarterjie/yolov12/issues)
- 💡 มีไอเดีย? [เปิด Discussion](https://github.com/sunsmarterjie/yolov12/discussions)
- 📧 ติดต่อ: [Email](mailto:support@ultralytics.com)

---

## 🙏 Acknowledgments

ขอขอบคุณ:
- University at Buffalo & Chinese Academy of Sciences
- Ultralytics Team
- Open Source Community
- ทุกคนที่มีส่วนร่วมในโปรเจกต์นี้

---

<div align="center">

### 🎉 เริ่มต้นการเรียนรู้ YOLO12 กันเลย!

[📖 เริ่มจากพื้นฐาน](docs/01-basics.md) | [💻 ดูตัวอย่างโค้ด](examples/) | [🎓 ทำ Workshop](workshops/)

---

**Made with ❤️ for AI & Computer Vision Community**

*Last Updated: November 10, 2025*

</div>
