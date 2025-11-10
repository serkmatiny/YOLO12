# 🎓 Workshop 2: ระบบนับจำนวนคนในห้อง

> สร้างระบบนับจำนวนคนที่เข้า-ออกห้องแบบอัตโนมัติ

---

## 🎯 วัตถุประสงค์

- ✅ ใช้ Object Tracking
- ✅ นับจำนวนคนที่ผ่านเส้น
- ✅ แยกนับคนเข้า-ออก
- ✅ สร้าง Dashboard

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python numpy matplotlib
```

---

## 🚀 ขั้นตอนการทำ

### Step 1: Basic People Counter

```python
# people_counter.py
from ultralytics import YOLO
from collections import defaultdict
import cv2
import numpy as np

class PeopleCounter:
    """นับจำนวนคนที่ผ่านเส้น"""

    def __init__(self, model_path='yolo12n.pt', line_position=0.5):
        self.model = YOLO(model_path)
        self.line_position = line_position  # 0.0-1.0 (เป็นสัดส่วน)

        # เก็บประวัติตำแหน่ง
        self.track_history = defaultdict(list)

        # นับจำนวน
        self.count_in = 0
        self.count_out = 0
        self.crossed_ids = set()

    def process_frame(self, frame):
        """ประมวลผล 1 frame"""

        h, w = frame.shape[:2]
        line_y = int(h * self.line_position)

        # Track objects
        results = self.model.track(frame, persist=True, verbose=False, classes=[0])  # class 0 = person

        # วาดเส้นนับ
        cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 0), 3)
        cv2.putText(frame, 'COUNT LINE', (10, line_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                center_y = (y1 + y2) / 2

                # เก็บประวัติ
                self.track_history[track_id].append(center_y)

                # เช็คว่าข้ามเส้นหรือยัง
                if len(self.track_history[track_id]) >= 2:
                    prev_y = self.track_history[track_id][-2]
                    curr_y = self.track_history[track_id][-1]

                    # ยังไม่เคยนับ ID นี้
                    if track_id not in self.crossed_ids:
                        # ข้ามจากบนลงล่าง (เข้า)
                        if prev_y < line_y <= curr_y:
                            self.count_in += 1
                            self.crossed_ids.add(track_id)
                            color = (0, 255, 0)  # เขียว

                        # ข้ามจากล่างขึ้นบน (ออก)
                        elif prev_y > line_y >= curr_y:
                            self.count_out += 1
                            self.crossed_ids.add(track_id)
                            color = (0, 0, 255)  # แดง

                        else:
                            color = (255, 255, 255)  # ขาว
                    else:
                        color = (128, 128, 128)  # เทา (นับแล้ว)

                    # วาดกรอบ
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'ID: {track_id}', (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # แสดงจำนวน
        cv2.putText(frame, f'IN: {self.count_in}', (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.putText(frame, f'OUT: {self.count_out}', (10, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.putText(frame, f'TOTAL: {self.count_in - self.count_out}', (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)

        return frame

def main():
    counter = PeopleCounter(line_position=0.5)

    # เปิด video
    cap = cv2.VideoCapture('people_video.mp4')  # หรือ 0 สำหรับ webcam

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ประมวลผล
        result_frame = counter.process_frame(frame)

        # แสดงผล
        cv2.imshow('People Counter', result_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # แสดงสถิติ
    print("\n📊 สถิติสุดท้าย:")
    print(f"  คนเข้า: {counter.count_in}")
    print(f"  คนออก: {counter.count_out}")
    print(f"  คงเหลือในห้อง: {counter.count_in - counter.count_out}")

if __name__ == "__main__":
    main()
```

### Step 2: Advanced Counter with Zones

```python
# zone_counter.py
from ultralytics import YOLO
import cv2
import numpy as np

class ZoneCounter:
    """นับคนในแต่ละ zone"""

    def __init__(self, model_path='yolo12n.pt'):
        self.model = YOLO(model_path)

        # กำหนด zones (polygon)
        self.zones = {
            'entrance': np.array([[100, 100], [300, 100], [300, 400], [100, 400]]),
            'main_area': np.array([[300, 100], [700, 100], [700, 500], [300, 500]]),
            'exit': np.array([[700, 100], [900, 100], [900, 400], [700, 400]])
        }

        # สีของแต่ละ zone
        self.zone_colors = {
            'entrance': (255, 0, 0),    # น้ำเงิน
            'main_area': (0, 255, 0),   # เขียว
            'exit': (0, 0, 255)         # แดง
        }

        # นับจำนวนในแต่ละ zone
        self.zone_counts = {zone: 0 for zone in self.zones}

    def point_in_polygon(self, point, polygon):
        """เช็คว่า point อยู่ใน polygon หรือไม่"""
        return cv2.pointPolygonTest(polygon, point, False) >= 0

    def process_frame(self, frame):
        """ประมวลผล 1 frame"""

        # วาด zones
        overlay = frame.copy()
        for zone_name, polygon in self.zones.items():
            color = self.zone_colors[zone_name]
            cv2.fillPoly(overlay, [polygon], color)

        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        # ตรวจจับคน
        results = self.model(frame, verbose=False, classes=[0])

        # รีเซ็ต count
        self.zone_counts = {zone: 0 for zone in self.zones}

        # นับคนในแต่ละ zone
        for r in results:
            boxes = r.boxes.xyxy.cpu()
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                center = (center_x, center_y)

                # เช็คว่าอยู่ zone ไหน
                in_zone = None
                for zone_name, polygon in self.zones.items():
                    if self.point_in_polygon(center, polygon):
                        self.zone_counts[zone_name] += 1
                        in_zone = zone_name
                        break

                # วาดกรอบ
                if in_zone:
                    color = self.zone_colors[in_zone]
                else:
                    color = (255, 255, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, center, 5, color, -1)

        # แสดง zone names และจำนวน
        y_offset = 30
        for zone_name, count in self.zone_counts.items():
            color = self.zone_colors[zone_name]
            text = f'{zone_name}: {count}'
            cv2.putText(frame, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            y_offset += 40

        return frame

def main():
    counter = ZoneCounter()
    cap = cv2.VideoCapture('people_video.mp4')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result_frame = counter.process_frame(frame)
        cv2.imshow('Zone Counter', result_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
```

### Step 3: Dashboard

```python
# dashboard.py
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
import threading

class CounterDashboard:
    """Dashboard แสดงสถิติแบบ real-time"""

    def __init__(self, max_history=100):
        self.max_history = max_history

        # ข้อมูลสำหรับกราฟ
        self.time_data = deque(maxlen=max_history)
        self.count_in_data = deque(maxlen=max_history)
        self.count_out_data = deque(maxlen=max_history)
        self.total_data = deque(maxlen=max_history)

        # สร้างกราฟ
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8))
        self.setup_plots()

    def setup_plots(self):
        """ตั้งค่ากราฟ"""

        # กราฟที่ 1: จำนวนเข้า-ออก
        self.line_in, = self.ax1.plot([], [], 'g-', label='IN', linewidth=2)
        self.line_out, = self.ax1.plot([], [], 'r-', label='OUT', linewidth=2)
        self.ax1.set_xlabel('Time (frames)')
        self.ax1.set_ylabel('Count')
        self.ax1.set_title('People In/Out Over Time')
        self.ax1.legend()
        self.ax1.grid(True)

        # กราฟที่ 2: จำนวนรวมในห้อง
        self.line_total, = self.ax2.plot([], [], 'b-', linewidth=2)
        self.ax2.set_xlabel('Time (frames)')
        self.ax2.set_ylabel('Total People')
        self.ax2.set_title('Total People in Room')
        self.ax2.grid(True)

    def update(self, frame_num, count_in, count_out):
        """อัพเดทข้อมูล"""

        self.time_data.append(frame_num)
        self.count_in_data.append(count_in)
        self.count_out_data.append(count_out)
        self.total_data.append(count_in - count_out)

        # อัพเดทกราฟ
        self.line_in.set_data(self.time_data, self.count_in_data)
        self.line_out.set_data(self.time_data, self.count_out_data)
        self.line_total.set_data(self.time_data, self.total_data)

        # ปรับ scale
        self.ax1.relim()
        self.ax1.autoscale_view()
        self.ax2.relim()
        self.ax2.autoscale_view()

        plt.tight_layout()

    def show(self):
        """แสดง dashboard"""
        plt.show()

# ใช้งานร่วมกับ PeopleCounter
# ... (implementation)
```

---

## 📊 ผลลัพธ์ที่คาดหวัง

- **Accuracy**: ~90-95% (ขึ้นกับคุณภาพวิดีโอ)
- **FPS**: ~20-30 FPS (กับ tracking)
- **False Positives**: <5% (ขึ้นกับความซับซ้อน)

---

## 🎯 Challenge

1. นับคนที่หยุดนิ่ง (loitering detection)
2. ตรวจจับคนล้ม (fall detection)
3. วัดระยะห่างระหว่างคน (social distancing)
4. Heatmap แสดงจุดที่มีคนเดินผ่านมาก

---

## 💡 Tips

1. **Tracking ไม่แม่นยำ**: ลด conf threshold
2. **นับซ้ำ**: เพิ่ม buffer zone รอบเส้นนับ
3. **แสงน้อย**: ปรับ exposure ของกล้อง
4. **คนชิดกัน**: ใช้ model ใหญ่ขึ้น (yolo12m/l)

---

<div align="center">

[⬅️ Workshop 1](../01_mask_detection/) | [🏠 หน้าหลัก](../../README.md) | [➡️ Workshop 3](../03_social_distancing/)

</div>
