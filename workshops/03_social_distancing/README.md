# 🎓 Workshop 3: ระบบตรวจจับระยะห่างทางสังคม (Social Distancing Monitor)

> สร้างระบบเฝ้าระวังระยะห่างระหว่างคนด้วย YOLO12

---

## 🎯 วัตถุประสงค์

- ✅ ตรวจจับคนและ Track การเคลื่อนไหว
- ✅ คำนวณระยะห่างระหว่างคน
- ✅ แจ้งเตือนเมื่อใกล้กันเกินไป
- ✅ สร้าง Heatmap แสดงพื้นที่เสี่ยง
- ✅ บันทึกสถิติและสร้างรายงาน

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python numpy matplotlib scipy
```

---

## 🚀 โค้ดหลัก

### Step 1: Social Distance Detector

```python
# social_distance_detector.py
from ultralytics import YOLO
import cv2
import numpy as np
from scipy.spatial import distance as dist
from collections import defaultdict

class SocialDistanceDetector:
    """ตรวจจับระยะห่างทางสังคม"""

    def __init__(self, model_path='yolo12n.pt', min_distance=150):
        """
        Args:
            model_path: path ของโมเดล
            min_distance: ระยะห่างขั้นต่ำ (pixels)
        """
        self.model = YOLO(model_path)
        self.min_distance = min_distance

        # สถิติ
        self.violations = 0
        self.total_people = 0
        self.violation_history = defaultdict(int)

        # Heatmap
        self.heatmap = None

        print(f"✅ โหลดโมเดล: {model_path}")
        print(f"⚠️ ระยะห่างขั้นต่ำ: {min_distance} pixels")

    def detect_violations(self, frame):
        """ตรวจจับการฝ่าฝืนระยะห่าง"""

        # ตรวจจับคน (class 0)
        results = self.model.track(frame, persist=True, verbose=False, classes=[0])

        # Initialize heatmap ถ้ายังไม่มี
        if self.heatmap is None:
            self.heatmap = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)

        violations = []
        people_positions = []

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            # คำนวณจุดกึ่งกลางล่างของแต่ละคน (เท้า)
            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                center_x = (x1 + x2) // 2
                bottom_y = y2  # จุดล่าง = เท้า

                people_positions.append({
                    'id': track_id,
                    'position': (center_x, bottom_y),
                    'box': (x1, y1, x2, y2)
                })

                # เพิ่มลง heatmap
                cv2.circle(self.heatmap, (center_x, bottom_y), 30, 1, -1)

            # ตรวจสอบระยะห่างระหว่างคน
            for i in range(len(people_positions)):
                for j in range(i + 1, len(people_positions)):
                    person1 = people_positions[i]
                    person2 = people_positions[j]

                    # คำนวณระยะห่าง
                    distance = dist.euclidean(person1['position'], person2['position'])

                    if distance < self.min_distance:
                        violations.append({
                            'id1': person1['id'],
                            'id2': person2['id'],
                            'distance': distance,
                            'pos1': person1['position'],
                            'pos2': person2['position'],
                            'box1': person1['box'],
                            'box2': person2['box']
                        })

                        # บันทึกประวัติ
                        self.violation_history[person1['id']] += 1
                        self.violation_history[person2['id']] += 1

            self.total_people = len(people_positions)
            self.violations = len(violations)

        return people_positions, violations

    def draw_results(self, frame, people_positions, violations):
        """วาดผลลัพธ์บนเฟรม"""

        # วาดกรอบคน
        violators = set()
        for v in violations:
            violators.add(v['id1'])
            violators.add(v['id2'])

        for person in people_positions:
            x1, y1, x2, y2 = person['box']
            person_id = person['id']

            # เลือกสี
            if person_id in violators:
                color = (0, 0, 255)  # แดง = ฝ่าฝืน
                label = f"ID {person_id} ⚠️ ALERT"
            else:
                color = (0, 255, 0)  # เขียว = ปลอดภัย
                label = f"ID {person_id} ✓ Safe"

            # วาดกรอบและ label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # วาดวงกลมที่เท้า
            cv2.circle(frame, person['position'], 5, color, -1)

        # วาดเส้นเชื่อมระหว่างคนที่ใกล้กันเกินไป
        for v in violations:
            cv2.line(frame, v['pos1'], v['pos2'], (0, 0, 255), 2)

            # แสดงระยะห่าง
            mid_x = (v['pos1'][0] + v['pos2'][0]) // 2
            mid_y = (v['pos1'][1] + v['pos2'][1]) // 2
            distance_text = f"{v['distance']:.0f}px"
            cv2.putText(frame, distance_text, (mid_x, mid_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # แสดงสถิติ
        cv2.rectangle(frame, (10, 10), (350, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (350, 120), (255, 255, 255), 2)

        cv2.putText(frame, f'People: {self.total_people}', (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Violations: {len(violations)}', (20, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f'Min Distance: {self.min_distance}px', (20, 95),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    def process_video(self, video_path, output_path=None):
        """ประมวลผลวิดีโอ"""
        print(f"\n🎥 ประมวลผลวิดีโอ: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ ไม่สามารถเปิดวิดีโอได้")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_num = 0
        total_violations = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ตรวจจับ
            people, violations = self.detect_violations(frame)

            # วาดผลลัพธ์
            frame = self.draw_results(frame, people, violations)

            # บันทึก
            if writer:
                writer.write(frame)

            total_violations += len(violations)

            frame_num += 1
            if frame_num % 30 == 0:
                print(f"\r   Frame: {frame_num} | Violations: {total_violations}", end='')

        print(f"\r   Frame: {frame_num} | Total Violations: {total_violations}")

        cap.release()
        if writer:
            writer.release()

        print(f"✅ เสร็จสิ้น!")
        if output_path:
            print(f"   บันทึกที่: {output_path}")

        return total_violations

    def create_heatmap(self, output_path='heatmap.jpg'):
        """สร้าง heatmap"""
        if self.heatmap is None:
            print("❌ ไม่มีข้อมูล heatmap")
            return

        # Normalize
        heatmap_normalized = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_normalized = heatmap_normalized.astype(np.uint8)

        # Apply gaussian blur
        heatmap_blurred = cv2.GaussianBlur(heatmap_normalized, (51, 51), 0)

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_blurred, cv2.COLORMAP_JET)

        # บันทึก
        cv2.imwrite(output_path, heatmap_colored)
        print(f"🗺️ บันทึก heatmap ที่: {output_path}")

    def generate_report(self, output_dir='social_distance_report'):
        """สร้างรายงาน"""
        import os
        from datetime import datetime

        os.makedirs(output_dir, exist_ok=True)

        # สถิติ
        with open(f'{output_dir}/report.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("Social Distance Monitoring Report\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("Summary:\n")
            f.write("-" * 60 + "\n")
            f.write(f"Minimum Distance: {self.min_distance} pixels\n")
            f.write(f"Total Violations: {self.violations}\n")
            f.write(f"Total People: {self.total_people}\n\n")

            f.write("Top Violators:\n")
            f.write("-" * 60 + "\n")
            for person_id, count in sorted(self.violation_history.items(),
                                          key=lambda x: x[1], reverse=True)[:10]:
                f.write(f"Person ID {person_id}: {count} violations\n")

        print(f"📄 รายงานบันทึกที่: {output_dir}/report.txt")


def main():
    print("👥 YOLO12 - Social Distance Monitoring")
    print("=" * 60)

    # สร้าง detector
    detector = SocialDistanceDetector(
        model_path='yolo12n.pt',
        min_distance=150  # ปรับตามความเหมาะสม
    )

    # ประมวลผลวิดีโอ
    video_path = 'crowded_video.mp4'  # เปลี่ยนเป็น path ของคุณ
    output_path = 'social_distance_output.mp4'

    detector.process_video(video_path, output_path)

    # สร้าง heatmap
    detector.create_heatmap('social_distance_heatmap.jpg')

    # สร้างรายงาน
    detector.generate_report('social_distance_report')

    print("\n✅ เสร็จสิ้นทุกขั้นตอน!")


if __name__ == "__main__":
    main()
```

---

## 🎯 Features

### 1. Real-time Detection
- ตรวจจับคนและ Track ID
- คำนวณระยะห่างแบบ real-time
- แจ้งเตือนทันทีเมื่อฝ่าฝืน

### 2. Visual Feedback
- สีเขียว = ปลอดภัย
- สีแดง = ใกล้กันเกินไป
- แสดงระยะห่างเป็นตัวเลข
- เส้นเชื่อมระหว่างคนที่ฝ่าฝืน

### 3. Heatmap
- แสดงพื้นที่ที่มีคนหนาแน่น
- ระบุจุดเสี่ยง

### 4. Statistics & Report
- จำนวนคนทั้งหมด
- จำนวนครั้งที่ฝ่าฝืน
- Top violators

---

## 📊 การปรับแต่ง

### ปรับระยะห่าง

```python
# ระยะห่างในหน่วย pixels
# ขึ้นกับมุมกล้องและความสูง

detector = SocialDistanceDetector(min_distance=100)  # ใกล้
detector = SocialDistanceDetector(min_distance=200)  # ไกล
```

### ปรับความไวในการตรวจจับ

```python
results = self.model.track(frame, conf=0.5)  # default
results = self.model.track(frame, conf=0.3)  # ไวขึ้น
```

---

## 🎯 Use Cases

1. **ห้างสรรพสินค้า** - เฝ้าระวังจำนวนคนในพื้นที่
2. **สำนักงาน** - ตรวจสอบระยะห่างในที่ทำงาน
3. **โรงพยาบาล** - รักษาระยะห่างในห้องรอ
4. **โรงเรียน** - เฝ้าระวังในโรงอาหาร
5. **สนามบิน** - ตรวจสอบในพื้นที่รอเช็คอิน

---

## 💡 Tips

1. **กล้องมุมสูง** - ติดกล้องสูงเพื่อมองเห็นได้ดี
2. **ปรับค่า min_distance** - ทดลองหาค่าที่เหมาะสม
3. **Calibration** - ใช้ reference object เพื่อแปลง pixel → meter
4. **Multi-camera** - ใช้หลายกล้องสำหรับพื้นที่กว้าง

---

## 📚 Extension Ideas

1. เพิ่มการแปลง pixel → เมตรจริง
2. เพิ่มการแจ้งเตือนผ่าน LINE/Email
3. สร้าง Dashboard แสดงสถิติแบบ real-time
4. เชื่อมต่อกับระบบนับคนเข้า-ออก
5. บันทึก log ลง database

---

<div align="center">

**⚠️ จำไว้ว่า: ระยะห่างทางสังคมช่วยลดการแพร่เชื้อ**

[⬅️ Workshop 2](../02_people_counter/) | [🏠 หน้าหลัก](../../README.md) | [➡️ Workshop 4](../04_anomaly_detection/)

</div>
