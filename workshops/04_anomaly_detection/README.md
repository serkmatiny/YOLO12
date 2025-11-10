# 🎓 Workshop 4: ระบบตรวจจับความผิดปกติในโรงงาน (Factory Anomaly Detection)

> สร้างระบบ AI ตรวจจับความผิดปกติและของเสียในสายการผลิต

---

## 🎯 วัตถุประสงค์

- ✅ ตรวจจับความผิดปกติของผลิตภัณฑ์
- ✅ แยกของดีและของเสีย
- ✅ นับและบันทึกสถิติ
- ✅ แจ้งเตือนเมื่อพบปัญหา
- ✅ สร้างรายงานคุณภาพ

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python numpy matplotlib pillow pandas
```

---

## 🏭 สถานการณ์

คุณเป็นวิศวกรในโรงงานผลิตชิ้นส่วนอิเล็กทรอนิกส์ ต้องการระบบตรวจสอบคุณภาพด้วย AI ที่สามารถ:
- ตรวจจับรอยร้าว, รอยบุบ, ตำหนิ
- แยกของดีออกจากของเสีย
- บันทึกข้อมูลสำหรับควบคุมคุณภาพ

---

## 🚀 โค้ดหลัก

### Step 1: Defect Detector

```python
# factory_anomaly_detector.py
from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import pandas as pd

class DefectDetector:
    """ระบบตรวจจับความผิดปกติในโรงงาน"""

    def __init__(self, model_path='yolo12m.pt'):
        """
        Args:
            model_path: path ของโมเดล (ใช้ model ที่ train แล้ว)
        """
        self.model = YOLO(model_path)

        # สถิติ
        self.stats = {
            'total_inspected': 0,
            'passed': 0,
            'failed': 0,
            'defect_types': {},
            'inspection_times': []
        }

        # Log
        self.inspection_log = []

        print(f"✅ โหลดโมเดล: {model_path}")

    def inspect_product(self, image, product_id=None):
        """ตรวจสอบผลิตภัณฑ์"""
        start_time = datetime.now()

        # ตรวจจับ
        results = self.model(image, verbose=False, conf=0.3)

        defects = []
        if len(results[0].boxes) > 0:
            boxes = results[0].boxes
            for box in boxes:
                defect = {
                    'type': self.model.names[int(box.cls[0])],
                    'confidence': float(box.conf[0]),
                    'bbox': box.xyxy[0].tolist(),
                    'severity': self._assess_severity(box.conf[0])
                }
                defects.append(defect)

                # นับประเภทข้อบกพร่อง
                defect_type = defect['type']
                self.stats['defect_types'][defect_type] = \
                    self.stats['defect_types'].get(defect_type, 0) + 1

        # ประเมินผล
        passed = len(defects) == 0
        quality_score = self._calculate_quality_score(defects)

        # อัพเดทสถิติ
        self.stats['total_inspected'] += 1
        if passed:
            self.stats['passed'] += 1
        else:
            self.stats['failed'] += 1

        # เวลาตรวจสอบ
        inspection_time = (datetime.now() - start_time).total_seconds()
        self.stats['inspection_times'].append(inspection_time)

        # สร้าง log
        log_entry = {
            'timestamp': start_time.isoformat(),
            'product_id': product_id,
            'passed': passed,
            'defect_count': len(defects),
            'defects': defects,
            'quality_score': quality_score,
            'inspection_time': inspection_time
        }
        self.inspection_log.append(log_entry)

        return {
            'passed': passed,
            'defects': defects,
            'quality_score': quality_score,
            'inspection_time': inspection_time
        }

    def _assess_severity(self, confidence):
        """ประเมินความรุนแรง"""
        if confidence > 0.8:
            return 'high'
        elif confidence > 0.5:
            return 'medium'
        else:
            return 'low'

    def _calculate_quality_score(self, defects):
        """คำนวณคะแนนคุณภาพ (0-100)"""
        if not defects:
            return 100.0

        # ลดคะแนนตามจำนวนและความรุนแรง
        penalty = 0
        for defect in defects:
            if defect['severity'] == 'high':
                penalty += 30
            elif defect['severity'] == 'medium':
                penalty += 15
            else:
                penalty += 5

        score = max(0, 100 - penalty)
        return score

    def visualize_inspection(self, image, result):
        """แสดงผลการตรวจสอบ"""
        img = image.copy()

        # สีตามผลการตรวจ
        if result['passed']:
            status_color = (0, 255, 0)  # เขียว
            status_text = "✓ PASSED"
        else:
            status_color = (0, 0, 255)  # แดง
            status_text = "✗ FAILED"

        # วาดข้อบกพร่อง
        for defect in result['defects']:
            x1, y1, x2, y2 = map(int, defect['bbox'])

            # เลือกสีตามความรุนแรง
            if defect['severity'] == 'high':
                color = (0, 0, 255)  # แดง
            elif defect['severity'] == 'medium':
                color = (0, 165, 255)  # ส้ม
            else:
                color = (0, 255, 255)  # เหลือง

            # วาดกรอบ
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"{defect['type']} ({defect['confidence']:.2f})"
            cv2.putText(img, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # แสดงสถานะ
        cv2.rectangle(img, (10, 10), (300, 150), (0, 0, 0), -1)
        cv2.rectangle(img, (10, 10), (300, 150), status_color, 3)

        cv2.putText(img, status_text, (20, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        cv2.putText(img, f"Quality: {result['quality_score']:.1f}%", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, f"Defects: {len(result['defects'])}", (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, f"Time: {result['inspection_time']*1000:.0f}ms", (20, 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return img

    def inspect_batch(self, image_dir, output_dir='inspection_results'):
        """ตรวจสอบกลุ่มผลิตภัณฑ์"""
        print(f"\n🔍 ตรวจสอบ batch จาก: {image_dir}")

        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        # หาไฟล์ภาพ
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(image_dir.glob(ext))

        print(f"   พบภาพ: {len(image_files)} ภาพ")

        # ตรวจสอบแต่ละภาพ
        for i, img_path in enumerate(image_files):
            print(f"\r   ตรวจสอบ: {i+1}/{len(image_files)}", end='')

            # อ่านภาพ
            image = cv2.imread(str(img_path))
            if image is None:
                continue

            # ตรวจสอบ
            result = self.inspect_product(image, product_id=img_path.stem)

            # แสดงผล
            annotated = self.visualize_inspection(image, result)

            # บันทึก
            output_path = output_dir / f"{img_path.stem}_result.jpg"
            cv2.imwrite(str(output_path), annotated)

        print(f"\r   ตรวจสอบ: {len(image_files)}/{len(image_files)} ✅")

    def generate_report(self, output_dir='quality_report'):
        """สร้างรายงานคุณภาพ"""
        print(f"\n📊 สร้างรายงาน...")

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        # 1. สรุปสถิติ
        pass_rate = (self.stats['passed'] / self.stats['total_inspected'] * 100
                     if self.stats['total_inspected'] > 0 else 0)

        avg_inspection_time = (np.mean(self.stats['inspection_times'])
                              if self.stats['inspection_times'] else 0)

        # 2. สร้าง DataFrame
        df = pd.DataFrame(self.inspection_log)
        df.to_csv(output_dir / 'inspection_log.csv', index=False, encoding='utf-8-sig')

        # 3. สร้างกราฟ
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 3.1 Pass/Fail ratio
        ax = axes[0, 0]
        labels = ['Passed', 'Failed']
        sizes = [self.stats['passed'], self.stats['failed']]
        colors = ['#90EE90', '#FFB6C6']
        ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax.set_title('Pass/Fail Ratio')

        # 3.2 Defect types
        ax = axes[0, 1]
        if self.stats['defect_types']:
            defect_types = list(self.stats['defect_types'].keys())
            defect_counts = list(self.stats['defect_types'].values())
            ax.bar(defect_types, defect_counts, color='coral')
            ax.set_xlabel('Defect Type')
            ax.set_ylabel('Count')
            ax.set_title('Defect Distribution')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        else:
            ax.text(0.5, 0.5, 'No defects detected', ha='center', va='center')
            ax.set_title('Defect Distribution')

        # 3.3 Quality score distribution
        ax = axes[1, 0]
        quality_scores = [log['quality_score'] for log in self.inspection_log]
        ax.hist(quality_scores, bins=20, color='skyblue', edgecolor='black')
        ax.set_xlabel('Quality Score')
        ax.set_ylabel('Frequency')
        ax.set_title('Quality Score Distribution')
        ax.axvline(np.mean(quality_scores), color='red', linestyle='--',
                  label=f'Mean: {np.mean(quality_scores):.1f}')
        ax.legend()

        # 3.4 Inspection time
        ax = axes[1, 1]
        times_ms = [t * 1000 for t in self.stats['inspection_times']]
        ax.plot(times_ms, marker='o', linestyle='-', markersize=3)
        ax.set_xlabel('Product Number')
        ax.set_ylabel('Inspection Time (ms)')
        ax.set_title('Inspection Time Over Products')
        ax.axhline(np.mean(times_ms), color='red', linestyle='--',
                  label=f'Mean: {np.mean(times_ms):.1f}ms')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'quality_report.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 4. สร้างรายงาน text
        with open(output_dir / 'report.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("Quality Control Report\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("Summary:\n")
            f.write("-" * 70 + "\n")
            f.write(f"Total Inspected: {self.stats['total_inspected']:,}\n")
            f.write(f"Passed: {self.stats['passed']:,} ({pass_rate:.1f}%)\n")
            f.write(f"Failed: {self.stats['failed']:,} ({100-pass_rate:.1f}%)\n")
            f.write(f"Average Quality Score: {np.mean(quality_scores):.2f}\n")
            f.write(f"Average Inspection Time: {avg_inspection_time*1000:.2f} ms\n\n")

            f.write("Defect Statistics:\n")
            f.write("-" * 70 + "\n")
            if self.stats['defect_types']:
                for defect_type, count in sorted(self.stats['defect_types'].items(),
                                                 key=lambda x: x[1], reverse=True):
                    percentage = (count / self.stats['failed'] * 100
                                 if self.stats['failed'] > 0 else 0)
                    f.write(f"{defect_type:20s}: {count:4d} ({percentage:5.1f}%)\n")
            else:
                f.write("No defects detected\n")

        print(f"✅ รายงานบันทึกที่: {output_dir}/")
        print(f"   - quality_report.png")
        print(f"   - inspection_log.csv")
        print(f"   - report.txt")

        print(f"\n📊 สรุป:")
        print(f"   Pass Rate: {pass_rate:.1f}%")
        print(f"   Total Inspected: {self.stats['total_inspected']}")
        print(f"   Average Time: {avg_inspection_time*1000:.1f}ms")


def main():
    print("🏭 YOLO12 - Factory Anomaly Detection")
    print("=" * 70)

    # สร้าง detector
    # หมายเหตุ: ต้อง train โมเดลเองก่อนด้วย dataset ของความผิดปกติ
    detector = DefectDetector(model_path='defect_model.pt')

    # ตรวจสอบ batch
    detector.inspect_batch(
        image_dir='products/',
        output_dir='inspection_results'
    )

    # สร้างรายงาน
    detector.generate_report(output_dir='quality_report')

    print("\n✅ เสร็จสิ้นทุกขั้นตอน!")


if __name__ == "__main__":
    main()
```

---

## 🎓 การ Train โมเดล

### Step 1: เตรียม Dataset

```python
# prepare_defect_dataset.py
"""
โครงสร้าง dataset:
defect_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml

Classes:
- crack (รอยร้าว)
- scratch (รอยขีดข่วน)
- dent (รอยบุบ)
- stain (รอยเปื้อน)
- missing_part (ขาดชิ้นส่วน)
"""

# data.yaml
path: ../defect_dataset
train: images/train
val: images/val

names:
  0: crack
  1: scratch
  2: dent
  3: stain
  4: missing_part

nc: 5
```

### Step 2: Train

```python
from ultralytics import YOLO

model = YOLO('yolo12m.pt')

results = model.train(
    data='defect_dataset/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,

    # สำคัญสำหรับงานควบคุมคุณภาพ
    degrees=0,        # ไม่หมุนภาพ (มุมมองคงที่)
    translate=0.05,   # เลื่อนนิดหน่อย
    scale=0.2,        # zoom น้อย
    fliplr=0.3,       # พลิกซ้าย-ขวานิดหน่อย
    flipud=0,         # ไม่พลิกขึ้น-ลง

    # ปรับ hyperparameters
    lr0=0.01,
    patience=20,

    name='defect_detection'
)
```

---

## 📊 การใช้งานจริง

### Real-time Inspection

```python
cap = cv2.VideoCapture(0)  # กล้อง

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ตรวจสอบ
    result = detector.inspect_product(frame)

    # แสดงผล
    annotated = detector.visualize_inspection(frame, result)
    cv2.imshow('Quality Control', annotated)

    # บันทึกถ้าพบความผิดปกติ
    if not result['passed']:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        cv2.imwrite(f'defects/defect_{timestamp}.jpg', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
```

---

## 🎯 Use Cases

1. **โรงงานอิเล็กทรอนิกส์** - ตรวจ PCB, ชิ้นส่วน
2. **โรงงานยานยนต์** - ตรวจเคลือบสี, ชิ้นส่วน
3. **โรงงานอาหาร** - ตรวจบรรจุภัณฑ์, สิ่งปนเปื้อน
4. **โรงงานสิ่งทอ** - ตรวจผ้า, รอยตำหนิ
5. **โรงงานเภสัชกรรม** - ตรวจยา, บรรจุภัณฑ์

---

## 💡 Tips สำหรับงานจริง

### 1. แสงสว่าง
```python
# ใช้แสงคงที่ ไม่มีเงา
# ติด LED แสงสว่างเต็มที่รอบสายการผลิต
```

### 2. มุมกล้อง
```python
# ติดกล้องตรง ไม่เอียง
# ระยะห่างคงที่
```

### 3. Background
```python
# พื้นหลังสีเรียบ ตัดกันกับสินค้า
# สีขาว/เทาทำงานได้ดี
```

### 4. Calibration
```python
# Calibrate ทุกครั้งที่เปลี่ยนสินค้า
# ใช้ reference object
```

---

## 📈 Metrics สำคัญ

### 1. Pass Rate
```
Pass Rate = (Passed / Total) × 100%
เป้าหมาย: > 95%
```

### 2. False Positive Rate
```
FPR = (False Alarms / Total) × 100%
เป้าหมาย: < 2%
```

### 3. Inspection Speed
```
Target: < 500ms per product
```

### 4. Accuracy
```
Target: > 98%
```

---

## 🚀 Advanced Features

### 1. Multi-Stage Inspection
```python
# Stage 1: Quick scan (fast model)
# Stage 2: Detailed inspection (accurate model)
```

### 2. Automated Sorting
```python
# เชื่อมกับ PLC
# ของดี → Line A
# ของเสีย → Line B
```

### 3. Trend Analysis
```python
# วิเคราะห์แนวโน้มความผิดปกติ
# Predictive maintenance
```

---

## ✅ Checklist

- [ ] เตรียม dataset (1000+ ภาพ)
- [ ] Train model (100 epochs)
- [ ] Validate (accuracy > 95%)
- [ ] ทดสอบกับสินค้าจริง
- [ ] ปรับแสงและมุมกล้อง
- [ ] ตั้งค่า threshold
- [ ] สร้างระบบบันทึก log
- [ ] เชื่อมต่อกับสายการผลิต

---

<div align="center">

**🏭 Quality First! ตรวจสอบทุกชิ้น รักษามาตรฐาน**

[⬅️ Workshop 3](../03_social_distancing/) | [🏠 หน้าหลัก](../../README.md)

</div>
