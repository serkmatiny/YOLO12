# 🎓 Tutorial: เริ่มต้นกับ YOLO12 แบบ Step-by-Step

> **"การเดินทางพันไมล์ เริ่มต้นด้วยย่างก้าวเดียว"** 🚶

---

## 🎯 สำหรับใคร?

Tutorial นี้เหมาะกับ:
- ✅ ไม่เคยเขียนโปรแกรมมาก่อน
- ✅ เคยเขียนโปรแกรมแต่ไม่เคยใช้ AI
- ✅ อยากเริ่มต้นกับ YOLO12

**ใช้เวลา:** ~30-45 นาที

---

## 📋 ขั้นตอนทั้งหมด

1. [ติดตั้ง Python](#step-1-ติดตั้ง-python)
2. [ติดตั้ง YOLO12](#step-2-ติดตั้ง-yolo12)
3. [โปรแกรมแรก: Hello YOLO!](#step-3-โปรแกรมแรก-hello-yolo)
4. [ตรวจจับจากภาพ](#step-4-ตรวจจับจากภาพ)
5. [ตรวจจับจากวิดีโอ](#step-5-ตรวจจับจากวิดีโอ)
6. [ตรวจจับจาก Webcam](#step-6-ตรวจจับจาก-webcam)

---

## Step 1: ติดตั้ง Python

### Windows 🪟

**1.1 ดาวน์โหลด Python**
- ไปที่: https://www.python.org/downloads/
- กดปุ่ม "Download Python 3.11.x"
- รันไฟล์ที่ดาวน์โหลดมา

**1.2 ติดตั้ง (สำคัญ! ⚠️)**
- ✅ **เลือก "Add Python to PATH"** (ต้องติ๊กเบอร์นี้!)
- กด "Install Now"
- รอให้เสร็จ

**1.3 ตรวจสอบ**
- เปิด Command Prompt (กดปุ่ม Windows + R, พิมพ์ `cmd`, Enter)
- พิมพ์: `python --version`
- ถ้าเห็นเลขเวอร์ชัน → สำเร็จ! ✅

```
C:\Users\You> python --version
Python 3.11.5
```

### macOS 🍎

```bash
# ติดตั้งผ่าน Homebrew (แนะนำ)
brew install python

# ตรวจสอบ
python3 --version
```

### Linux 🐧

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install python3 python3-pip

# ตรวจสอบ
python3 --version
```

---

## Step 2: ติดตั้ง YOLO12

### 2.1 เปิด Terminal/Command Prompt

**Windows:** Windows + R → พิมพ์ `cmd` → Enter
**macOS:** Command + Space → พิมพ์ `terminal` → Enter
**Linux:** Ctrl + Alt + T

### 2.2 ติดตั้ง ultralytics

พิมพ์คำสั่งนี้แล้วกด Enter:

```bash
pip install ultralytics
```

**รอสักครู่...** (1-3 นาที)

จะเห็น:
```
Collecting ultralytics
  Downloading ultralytics-8.1.0-py3-none-any.whl
...
Successfully installed ultralytics-8.1.0
```

### 2.3 ตรวจสอบ

พิมพ์:

```bash
python -c "from ultralytics import YOLO; print('Success!')"
```

ถ้าเห็น `Success!` → พร้อมแล้ว! 🎉

**มุกตลก:**
> "ติดตั้ง AI ง่ายกว่าติดตั้งเกม! (ไม่ต้อง crack 😂)"

---

## Step 3: โปรแกรมแรก "Hello YOLO!"

### 3.1 สร้างโฟลเดอร์

```bash
# สร้างโฟลเดอร์สำหรับโปรเจค
mkdir yolo_tutorial
cd yolo_tutorial
```

### 3.2 สร้างไฟล์ `hello_yolo.py`

**Windows:**
- เปิด Notepad
- คัดลอกโค้ดข้างล่าง
- Save As → `hello_yolo.py` (ตั้งชื่อตรงนี้!)
- Save type → "All Files" (สำคัญ!)

**macOS/Linux:**
```bash
nano hello_yolo.py
# หรือใช้ text editor อื่นๆ
```

### 3.3 คัดลอกโค้ดนี้:

```python
"""
โปรแกรมแรก: Hello YOLO12!
ตรวจจับวัตถุในภาพ
"""

print("🤖 กำลังเริ่มต้น YOLO12...")

# 1. Import YOLO
from ultralytics import YOLO

# 2. โหลดโมเดล (ครั้งแรกจะดาวน์โหลดอัตโนมัติ)
print("📥 กำลังโหลดโมเดล...")
model = YOLO('yolo12n.pt')  # 'n' = nano (เล็กสุด, เร็วสุด)
print("✅ โหลดเสร็จแล้ว!")

# 3. ตรวจจับจากภาพตัวอย่าง
print("🔍 กำลังวิเคราะห์ภาพ...")
results = model('https://ultralytics.com/images/bus.jpg')

# 4. แสดงผลลัพธ์
print("\n📊 ผลลัพธ์:")
for r in results:
    for box in r.boxes:
        # ดึงข้อมูล
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        # แสดงผล
        print(f"  ✨ เจอ {class_name} (มั่นใจ {confidence*100:.1f}%)")

# 5. แสดงภาพ
print("\n🖼️ กำลังแสดงภาพ...")
results[0].show()

print("\n🎉 เสร็จสมบูรณ์!")
print("กด Enter เพื่อปิดหน้าต่างภาพ...")
input()
```

### 3.4 รันโปรแกรม!

```bash
python hello_yolo.py
```

**ผลลัพธ์ที่คาดหวัง:**

```
🤖 กำลังเริ่มต้น YOLO12...
📥 กำลังโหลดโมเดล...
Downloading yolo12n.pt...
✅ โหลดเสร็จแล้ว!
🔍 กำลังวิเคราะห์ภาพ...

📊 ผลลัพธ์:
  ✨ เจอ bus (มั่นใจ 92.3%)
  ✨ เจอ person (มั่นใจ 88.7%)
  ✨ เจอ person (มั่นใจ 85.1%)

🖼️ กำลังแสดงภาพ...
🎉 เสร็จสมบูรณ์!
```

**จะเห็นหน้าต่างเปิดขึ้นมา** แสดงภาพรถบัสที่มีกรอบวัตถุ!

**ยินดีด้วย! 🎉 คุณเพิ่งรันโปรแกรม AI โปรแกรมแรก!**

---

## Step 4: ตรวจจับจากภาพของคุณเอง

### 4.1 หาภาพ

- ถ่ายรูปด้วยมือถือ หรือ
- ดาวน์โหลดจาก Google Images

**Tips:** ภาพที่มีคน, รถ, สัตว์ จะเจอง่าย!

### 4.2 วางภาพไว้ใน folder เดียวกับโค้ด

```
yolo_tutorial/
├── hello_yolo.py
└── my_photo.jpg  ← ไฟล์ภาพของคุณ
```

### 4.3 สร้างโปรแกรมใหม่: `detect_my_photo.py`

```python
"""
ตรวจจับวัตถุจากภาพของฉันเอง!
"""

from ultralytics import YOLO

# โหลดโมเดล
model = YOLO('yolo12n.pt')

# ตรวจจับ (เปลี่ยนชื่อไฟล์เป็นของคุณ!)
results = model('my_photo.jpg')

# แสดงผลลัพธ์
print("พบวัตถุ:")
for r in results:
    for box in r.boxes:
        name = model.names[int(box.cls)]
        conf = box.conf[0]
        print(f"- {name}: {conf*100:.1f}%")

# แสดงภาพ
results[0].show()
```

### 4.4 รัน!

```bash
python detect_my_photo.py
```

**มุกตลก:**
> "ถ้า AI เจอหน้าคุณ แสดงว่าคุณเป็นคน!
> ถ้าไม่เจอ... คุณอาจเป็นผี! 👻 (หรือภาพมืดเกินไป 😅)"

---

## Step 5: ตรวจจับจากวิดีโอ

### 5.1 สร้างไฟล์ `detect_video.py`

```python
"""
ตรวจจับวัตถุจากวิดีโอ
"""

from ultralytics import YOLO

# โหลดโมเดล
model = YOLO('yolo12n.pt')

# ตรวจจับจากวิดีโอ
results = model.predict(
    source='your_video.mp4',  # เปลี่ยนเป็น path ของคุณ
    save=True,                # บันทึกวิดีโอผลลัพธ์
    conf=0.5                  # ความมั่นใจขั้นต่ำ
)

print("✅ เสร็จแล้ว!")
print("ผลลัพธ์อยู่ที่: runs/detect/predict/your_video.mp4")
```

### 5.2 รัน!

```bash
python detect_video.py
```

**รอซักครู่...** (ขึ้นกับความยาววิดีโอ)

วิดีโอผลลัพธ์จะบันทึกที่ `runs/detect/predict/`

---

## Step 6: ตรวจจับจาก Webcam (Real-time!)

### 6.1 สร้างไฟล์ `webcam_detection.py`

```python
"""
ตรวจจับแบบ Real-time จาก Webcam!
"""

from ultralytics import YOLO
import cv2

print("🎥 กำลังเปิด Webcam...")

# โหลดโมเดล
model = YOLO('yolo12n.pt')

# เปิด webcam (0 = webcam แรก)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ ไม่สามารถเปิด webcam ได้!")
    exit()

print("✅ Webcam พร้อมแล้ว!")
print("กด 'q' เพื่อออก")

while True:
    # อ่านเฟรม
    ret, frame = cap.read()
    if not ret:
        break

    # ตรวจจับ
    results = model(frame, verbose=False)

    # วาดกรอบ
    annotated = results[0].plot()

    # แสดงผล
    cv2.imshow('YOLO12 Webcam', annotated)

    # กด 'q' เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ปิด
cap.release()
cv2.destroyAllWindows()

print("👋 ปิดโปรแกรมแล้ว!")
```

### 6.2 รัน!

```bash
python webcam_detection.py
```

**จะเห็นหน้าต่างแสดงภาพจาก webcam พร้อมกรอบวัตถุ!** 🎥

กด `q` เพื่อออก

**มุกตลก:**
> "ยินดีด้วย! คุณเพิ่งสร้าง AI ที่มองเห็นคุณได้!
> (ไม่ต้องกลัว มันไม่ได้บันทึกนะ... หรือเปล่า? 😏)"

---

## 🎯 สรุป: สิ่งที่คุณทำได้แล้ว!

✅ ติดตั้ง Python และ YOLO12
✅ รันโปรแกรม AI โปรแกรมแรก
✅ ตรวจจับวัตถุจากภาพ
✅ ตรวจจับวัตถุจากวิดีโอ
✅ ตรวจจับแบบ Real-time จาก Webcam

**เวลาที่ใช้:** ~30-45 นาที

**Level ตอนนี้:** Beginner → Intermediate! 🎓

---

## 🚀 ก้าวต่อไป

ตอนนี้คุณพร้อมแล้วสำหรับ:

1. 📚 [ตัวอย่าง 10 ตัวอย่าง](../examples/) - เรียนรู้เทคนิคต่างๆ
2. 🎓 [Workshops 4 workshops](../workshops/) - โปรเจคจริง
3. 🏋️ [Training โมเดลเอง](../docs/02-intermediate.md) - สอน AI ให้รู้จักของคุณ

---

## ❓ แก้ปัญหา

### ปัญหา: "command not found: python"
**วิธีแก้:**
- ลอง `python3` แทน `python`
- ตรวจสอบว่าเลือก "Add to PATH" ตอนติดตั้ง

### ปัญหา: "No module named 'ultralytics'"
**วิธีแก้:**
```bash
pip install ultralytics --upgrade
```

### ปัญหา: Webcam ไม่ทำงาน
**วิธีแก้:**
- ตรวจสอบว่า webcam เปิดอยู่
- ลองเปลี่ยนจาก `cv2.VideoCapture(0)` เป็น `(1)` หรือ `(2)`
- ปิดโปรแกรมอื่นที่ใช้ webcam

### ปัญหาอื่นๆ
ดูที่: [Troubleshooting Guide](../docs/TROUBLESHOOTING.md)

---

<div align="center">

**🎉 ยินดีด้วย! คุณเริ่มต้นกับ YOLO12 แล้ว! 🎉**

**"The journey of a thousand miles begins with a single step."**

**คุณเพิ่งเดินก้าวแรกแล้ว! 🚶→🏃→🚀**

[⬅️ กลับหน้าหลัก](../README.md) | [➡️ ตัวอย่างถัดไป](../examples/) | [🎓 Workshops](../workshops/)

</div>

---

**Made with ❤️ for beginners | 2025**
