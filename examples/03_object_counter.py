"""
ตัวอย่างที่ 3: นับจำนวนวัตถุ (Object Counter)

เรียนรู้:
- นับจำนวนวัตถุแต่ละประเภท
- สร้างกราฟแสดงผล
- บันทึกสถิติ
"""

from ultralytics import YOLO
import cv2
from collections import Counter
import matplotlib.pyplot as plt

def count_objects(image_path, save_stats=True):
    """นับจำนวนวัตถุในภาพ"""

    print(f"🔍 กำลังวิเคราะห์: {image_path}")

    # โหลดโมเดล
    model = YOLO('yolo12n.pt')

    # ตรวจจับวัตถุ
    results = model(image_path, conf=0.5)

    # นับจำนวนแต่ละประเภท
    detections = results[0].boxes
    class_ids = [int(box.cls[0]) for box in detections]
    class_names = [model.names[cls_id] for cls_id in class_ids]

    # นับจำนวน
    counts = Counter(class_names)

    # แสดงผลลัพธ์
    print("\n📊 ผลการนับ:")
    print("-" * 40)
    total = 0
    for obj_name, count in counts.most_common():
        print(f"  {obj_name:20s}: {count:3d}")
        total += count
    print("-" * 40)
    print(f"  {'รวมทั้งหมด':20s}: {total:3d}")

    # สร้างกราฟ
    if counts and save_stats:
        plt.figure(figsize=(12, 6))

        # Bar chart
        plt.subplot(1, 2, 1)
        objects = list(counts.keys())
        values = list(counts.values())
        plt.bar(objects, values, color='skyblue')
        plt.xlabel('ประเภทวัตถุ')
        plt.ylabel('จำนวน')
        plt.title('จำนวนวัตถุแต่ละประเภท')
        plt.xticks(rotation=45, ha='right')

        # Pie chart
        plt.subplot(1, 2, 2)
        plt.pie(values, labels=objects, autopct='%1.1f%%', startangle=90)
        plt.title('สัดส่วนวัตถุแต่ละประเภท')

        plt.tight_layout()
        plt.savefig('object_counts.png', dpi=150, bbox_inches='tight')
        print("\n💾 บันทึกกราฟที่: object_counts.png")

    return counts

def count_objects_in_video(video_path, target_classes=None):
    """นับจำนวนวัตถุในวิดีโอแบบ real-time"""

    print(f"🎥 กำลังวิเคราะห์วิดีโอ: {video_path}")

    model = YOLO('yolo12n.pt')
    cap = cv2.VideoCapture(video_path)

    # เก็บสถิติ
    frame_counts = []
    total_objects = Counter()

    frame_num = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ตรวจจับวัตถุ
        results = model(frame, verbose=False, conf=0.5)

        # นับในเฟรมนี้
        detections = results[0].boxes
        class_ids = [int(box.cls[0]) for box in detections]
        class_names = [model.names[cls_id] for cls_id in class_ids]

        # กรองเฉพาะ class ที่ต้องการ (ถ้ามี)
        if target_classes:
            class_names = [name for name in class_names if name in target_classes]

        # นับ
        frame_count = Counter(class_names)
        frame_counts.append(len(class_names))
        total_objects.update(class_names)

        # วาดผลลัพธ์
        annotated = results[0].plot()
        cv2.putText(annotated, f'Frame: {frame_num}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f'Objects: {len(class_names)}', (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Object Counter', annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_num += 1

    cap.release()
    cv2.destroyAllWindows()

    # แสดงสถิติรวม
    print("\n📊 สถิติรวมทั้งวิดีโอ:")
    print("-" * 40)
    for obj_name, count in total_objects.most_common():
        print(f"  {obj_name:20s}: {count:3d}")

    print(f"\n  จำนวนเฟรมทั้งหมด: {frame_num}")
    print(f"  เฉลี่ยวัตถุต่อเฟรม: {sum(frame_counts)/len(frame_counts):.1f}")

    # สร้างกราฟแนวโน้ม
    plt.figure(figsize=(12, 5))
    plt.plot(frame_counts)
    plt.xlabel('เฟรม')
    plt.ylabel('จำนวนวัตถุ')
    plt.title('จำนวนวัตถุในแต่ละเฟรม')
    plt.grid(True)
    plt.savefig('video_object_trend.png', dpi=150, bbox_inches='tight')
    print("\n💾 บันทึกกราฟที่: video_object_trend.png")

    return total_objects

def main():
    print("🔢 YOLO12 - Object Counter")
    print("=" * 50)

    # ตัวอย่างที่ 1: นับจากภาพ
    print("\n=== ตัวอย่างที่ 1: นับจากภาพ ===")
    counts = count_objects('test_image.jpg')

    # ตัวอย่างที่ 2: นับจากวิดีโอ (optional)
    # print("\n=== ตัวอย่างที่ 2: นับจากวิดีโอ ===")
    # video_counts = count_objects_in_video('test_video.mp4')

    # ตัวอย่างที่ 3: นับเฉพาะ คน และ รถ
    # print("\n=== ตัวอย่างที่ 3: นับเฉพาะบางประเภท ===")
    # specific_counts = count_objects_in_video(
    #     'test_video.mp4',
    #     target_classes=['person', 'car', 'truck']
    # )

    print("\n✅ เสร็จสิ้น!")

if __name__ == "__main__":
    main()
