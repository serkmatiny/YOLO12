"""
ตัวอย่างที่ 1: การตรวจจับวัตถุพื้นฐาน (Basic Detection)

เรียนรู้:
- โหลด YOLO12 model
- ตรวจจับวัตถุจากภาพ
- แสดงและบันทึกผลลัพธ์
"""

from ultralytics import YOLO
import cv2

def main():
    print("🚀 YOLO12 - Basic Detection")
    print("=" * 50)

    # 1. โหลดโมเดล
    print("\n📥 กำลังโหลดโมเดล...")
    model = YOLO('yolo12n.pt')  # n = nano (เล็กที่สุด, เร็วที่สุด)
    print("✅ โหลดเสร็จแล้ว!")

    # 2. ตรวจจับจากภาพ
    print("\n🔍 กำลังตรวจจับวัตถุ...")

    # แทนที่ด้วย path ของภาพคุณ
    image_path = 'test_image.jpg'

    results = model(image_path, conf=0.5)

    # 3. แสดงผลลัพธ์
    print("\n📊 ผลลัพธ์:")
    for r in results:
        boxes = r.boxes
        print(f"  พบวัตถุ: {len(boxes)} ชิ้น")

        for i, box in enumerate(boxes):
            # ดึงข้อมูล
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            print(f"  {i+1}. {name} ({conf:.2%}) ที่ ({x1}, {y1})")

    # 4. แสดงภาพ
    print("\n🖼️ แสดงภาพ (กด 'q' เพื่อปิด)")
    results[0].show()

    # 5. บันทึกผลลัพธ์
    output_path = 'output_basic.jpg'
    results[0].save(output_path)
    print(f"\n💾 บันทึกที่: {output_path}")

    print("\n✅ เสร็จสิ้น!")

if __name__ == "__main__":
    main()
