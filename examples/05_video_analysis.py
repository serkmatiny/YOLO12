"""
ตัวอย่างที่ 5: Video Analysis - วิเคราะห์วิดีโอแบบละเอียด

เรียนรู้:
- ประมวลผลวิดีโอ
- สร้าง heatmap
- วิเคราะห์สถิติ
- สร้างรายงาน
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
from datetime import datetime
import json

class VideoAnalyzer:
    """วิเคราะห์วิดีโอด้วย YOLO12"""

    def __init__(self, model_path='yolo12n.pt', target_classes=None):
        self.model = YOLO(model_path)
        self.target_classes = target_classes  # None = ทั้งหมด

        # สถิติ
        self.frame_count = 0
        self.detections_per_frame = []
        self.class_counts = Counter()
        self.track_history = defaultdict(list)
        self.heatmap = None

        # ตั้งค่าสี
        self.colors = self._generate_colors(80)

    def _generate_colors(self, n):
        """สร้างสีสำหรับแต่ละ class"""
        colors = []
        for i in range(n):
            hue = i * 180 // n
            colors.append(tuple(cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2BGR
            )[0][0].tolist()))
        return colors

    def analyze_video(self, video_path, output_path=None, conf=0.5):
        """วิเคราะห์วิดีโอ"""
        print(f"🎥 เริ่มวิเคราะห์: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ ไม่สามารถเปิดวิดีโอได้")
            return

        # ข้อมูลวิดีโอ
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"   FPS: {fps}")
        print(f"   Resolution: {width}x{height}")
        print(f"   Total frames: {total_frames}")

        # เตรียม heatmap
        self.heatmap = np.zeros((height, width), dtype=np.float32)

        # เตรียม video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # ประมวลผลแต่ละเฟรม
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ตรวจจับ
            results = self.model.track(frame, persist=True, verbose=False, conf=conf)

            # วิเคราะห์
            frame = self._process_frame(frame, results[0])

            # บันทึก
            if writer:
                writer.write(frame)

            # แสดงความคืบหน้า
            self.frame_count += 1
            if self.frame_count % 30 == 0:
                progress = (self.frame_count / total_frames) * 100
                print(f"\r   Progress: {progress:.1f}%", end='')

        print(f"\r   Progress: 100.0%")

        # ปิดไฟล์
        cap.release()
        if writer:
            writer.release()

        print(f"✅ วิเคราะห์เสร็จสิ้น!")

    def _process_frame(self, frame, result):
        """ประมวลผล 1 เฟรม"""
        detections_count = 0

        if result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()
            confs = result.boxes.conf.cpu().numpy()

            for box, track_id, cls, conf in zip(boxes, track_ids, classes, confs):
                cls_name = self.model.names[cls]

                # กรอง class ถ้าต้องการ
                if self.target_classes and cls_name not in self.target_classes:
                    continue

                detections_count += 1
                self.class_counts[cls_name] += 1

                x1, y1, x2, y2 = map(int, box)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # เพิ่มลง heatmap
                cv2.circle(self.heatmap, (center_x, center_y), 20, 1, -1)

                # เก็บประวัติ
                self.track_history[track_id].append((center_x, center_y))

                # วาดกรอบ
                color = self.colors[cls]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label
                label = f'ID:{track_id} {cls_name} {conf:.2f}'
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # วาด trajectory
                if len(self.track_history[track_id]) > 1:
                    points = np.array(self.track_history[track_id][-30:], dtype=np.int32)
                    cv2.polylines(frame, [points], False, color, 2)

        # เก็บสถิติ
        self.detections_per_frame.append(detections_count)

        # แสดงข้อมูลบนเฟรม
        cv2.putText(frame, f'Frame: {self.frame_count}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f'Objects: {detections_count}', (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        return frame

    def generate_report(self, output_dir='analysis_results'):
        """สร้างรายงาน"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n📊 สร้างรายงาน...")

        # 1. สถิติทั่วไป
        stats = {
            'total_frames': self.frame_count,
            'total_detections': sum(self.detections_per_frame),
            'avg_detections_per_frame': np.mean(self.detections_per_frame),
            'max_detections_per_frame': max(self.detections_per_frame) if self.detections_per_frame else 0,
            'class_counts': dict(self.class_counts),
            'timestamp': datetime.now().isoformat()
        }

        # บันทึก JSON
        with open(f'{output_dir}/stats.json', 'w') as f:
            json.dump(stats, f, indent=2)

        # 2. กราฟจำนวนวัตถุ
        plt.figure(figsize=(15, 5))

        # 2.1 Line chart
        plt.subplot(1, 3, 1)
        plt.plot(self.detections_per_frame)
        plt.xlabel('Frame')
        plt.ylabel('Number of Objects')
        plt.title('Objects Detection Over Time')
        plt.grid(True)

        # 2.2 Histogram
        plt.subplot(1, 3, 2)
        plt.hist(self.detections_per_frame, bins=20, color='skyblue', edgecolor='black')
        plt.xlabel('Number of Objects')
        plt.ylabel('Frequency')
        plt.title('Distribution of Objects per Frame')

        # 2.3 Class distribution
        plt.subplot(1, 3, 3)
        if self.class_counts:
            classes = list(self.class_counts.keys())
            counts = list(self.class_counts.values())
            plt.bar(classes, counts, color='coral')
            plt.xlabel('Class')
            plt.ylabel('Total Count')
            plt.title('Object Class Distribution')
            plt.xticks(rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/statistics.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 3. Heatmap
        if self.heatmap is not None:
            # Normalize
            heatmap_normalized = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
            heatmap_normalized = heatmap_normalized.astype(np.uint8)

            # Apply colormap
            heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)

            # บันทึก
            cv2.imwrite(f'{output_dir}/heatmap.jpg', heatmap_colored)

        # 4. สร้างรายงาน text
        with open(f'{output_dir}/report.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("YOLO12 Video Analysis Report\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Timestamp: {stats['timestamp']}\n\n")

            f.write("Summary:\n")
            f.write("-" * 60 + "\n")
            f.write(f"Total Frames: {stats['total_frames']:,}\n")
            f.write(f"Total Detections: {stats['total_detections']:,}\n")
            f.write(f"Average per Frame: {stats['avg_detections_per_frame']:.2f}\n")
            f.write(f"Max per Frame: {stats['max_detections_per_frame']}\n\n")

            f.write("Class Distribution:\n")
            f.write("-" * 60 + "\n")
            for cls, count in sorted(self.class_counts.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / stats['total_detections']) * 100
                f.write(f"{cls:20s}: {count:6,} ({percentage:5.1f}%)\n")

        print(f"✅ รายงานบันทึกที่: {output_dir}/")
        print(f"   - stats.json")
        print(f"   - statistics.png")
        print(f"   - heatmap.jpg")
        print(f"   - report.txt")


def main():
    print("📹 YOLO12 - Video Analysis")
    print("=" * 60)

    # กำหนดค่า
    video_path = 'input_video.mp4'  # เปลี่ยนเป็น path ของคุณ
    output_path = 'analyzed_video.mp4'

    # สร้าง analyzer
    analyzer = VideoAnalyzer(
        model_path='yolo12n.pt',
        target_classes=None  # หรือ ['person', 'car'] เพื่อเลือก class
    )

    # วิเคราะห์
    analyzer.analyze_video(
        video_path=video_path,
        output_path=output_path,
        conf=0.5
    )

    # สร้างรายงาน
    analyzer.generate_report(output_dir='analysis_results')

    print("\n✅ เสร็จสิ้นทุกขั้นตอน!")


if __name__ == "__main__":
    main()
