"""
ตัวอย่างที่ 8: Instance Segmentation - แบ่งส่วนวัตถุ

เรียนรู้:
- Instance segmentation
- สร้าง mask
- นับพื้นที่
- Crop วัตถุออกมา
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

class SegmentationAnalyzer:
    """วิเคราะห์ instance segmentation"""

    def __init__(self, model_path='yolo12n-seg.pt'):
        self.model = YOLO(model_path)
        print(f"✅ โหลดโมเดล: {model_path}")

    def segment_image(self, image_path, conf=0.5):
        """Segment objects ในภาพ"""
        results = self.model(image_path, conf=conf)
        return results[0]

    def get_mask_area(self, mask):
        """คำนวณพื้นที่ของ mask (pixels)"""
        return np.sum(mask > 0)

    def crop_objects(self, image_path, output_dir='cropped_objects', conf=0.5):
        """Crop objects ออกมาเป็นไฟล์แยก"""
        print(f"\n✂️ Cropping objects from: {image_path}")

        # สร้างโฟลเดอร์
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        # อ่านภาพ
        image = cv2.imread(image_path)
        if image is None:
            print("❌ ไม่พบภาพ")
            return

        # Segment
        results = self.segment_image(image_path, conf=conf)

        if results.masks is None:
            print("❌ ไม่พบวัตถุ")
            return

        masks = results.masks.data.cpu().numpy()
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()

        print(f"   พบวัตถุ: {len(masks)} ชิ้น")

        # Crop แต่ละวัตถุ
        for i, (mask, box, cls) in enumerate(zip(masks, boxes, classes)):
            x1, y1, x2, y2 = map(int, box)
            cls_name = self.model.names[int(cls)]

            # Resize mask ให้ตรงกับภาพ
            mask_resized = cv2.resize(
                mask.astype(np.uint8),
                (image.shape[1], image.shape[0])
            )

            # ใช้ mask crop
            masked_img = image.copy()
            masked_img[mask_resized == 0] = 0  # ทำพื้นหลังเป็นสีดำ

            # Crop ตาม bounding box
            cropped = masked_img[y1:y2, x1:x2]

            # บันทึก
            output_path = output_dir / f'{cls_name}_{i:03d}.png'
            cv2.imwrite(str(output_path), cropped)

            print(f"   ✅ บันทึก: {output_path}")

    def create_colored_masks(self, image_path, output_path='colored_masks.jpg', conf=0.5):
        """สร้างภาพที่แสดง mask แต่ละวัตถุเป็นสีต่างกัน"""
        print(f"\n🎨 Creating colored masks...")

        # อ่านภาพ
        image = cv2.imread(image_path)
        if image is None:
            print("❌ ไม่พบภาพ")
            return

        # Segment
        results = self.segment_image(image_path, conf=conf)

        if results.masks is None:
            print("❌ ไม่พบวัตถุ")
            return

        # สร้างภาพสำหรับ masks
        mask_overlay = np.zeros_like(image)

        masks = results.masks.data.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()

        # สร้างสีแต่ละ class
        colors = {}
        for cls in set(classes):
            colors[int(cls)] = tuple(np.random.randint(0, 255, 3).tolist())

        print(f"   พบวัตถุ: {len(masks)} ชิ้น")

        # วาดแต่ละ mask
        for mask, cls in zip(masks, classes):
            # Resize mask
            mask_resized = cv2.resize(
                mask.astype(np.uint8),
                (image.shape[1], image.shape[0])
            )

            # เลือกสี
            color = colors[int(cls)]

            # วาด mask
            mask_overlay[mask_resized > 0] = color

        # รวมกับภาพต้นฉบับ
        alpha = 0.5
        result = cv2.addWeighted(image, 1 - alpha, mask_overlay, alpha, 0)

        # วาด labels
        boxes = results.boxes.xyxy.cpu().numpy()
        for box, cls in zip(boxes, classes):
            x1, y1, x2, y2 = map(int, box)
            cls_name = self.model.names[int(cls)]
            color = colors[int(cls)]

            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            cv2.putText(result, cls_name, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # บันทึก
        cv2.imwrite(output_path, result)
        print(f"✅ บันทึกที่: {output_path}")

    def analyze_object_sizes(self, image_path, conf=0.5):
        """วิเคราะห์ขนาดของวัตถุแต่ละชิ้น"""
        print(f"\n📏 วิเคราะห์ขนาดวัตถุ...")

        image = cv2.imread(image_path)
        if image is None:
            print("❌ ไม่พบภาพ")
            return

        results = self.segment_image(image_path, conf=conf)

        if results.masks is None:
            print("❌ ไม่พบวัตถุ")
            return

        masks = results.masks.data.cpu().numpy()
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()

        # วิเคราะห์แต่ละวัตถุ
        print(f"\n{'Class':<15} {'Area (pixels)':<15} {'Percentage':<10}")
        print("-" * 45)

        total_pixels = image.shape[0] * image.shape[1]
        object_stats = []

        for mask, box, cls in zip(masks, boxes, classes):
            cls_name = self.model.names[int(cls)]

            # Resize mask
            mask_resized = cv2.resize(
                mask.astype(np.uint8),
                (image.shape[1], image.shape[0])
            )

            # คำนวณพื้นที่
            area = self.get_mask_area(mask_resized)
            percentage = (area / total_pixels) * 100

            object_stats.append({
                'class': cls_name,
                'area': area,
                'percentage': percentage
            })

            print(f"{cls_name:<15} {area:<15,} {percentage:<10.2f}%")

        # สรุป
        total_area = sum(stat['area'] for stat in object_stats)
        print("-" * 45)
        print(f"{'Total':<15} {total_area:<15,} {(total_area/total_pixels)*100:<10.2f}%")

        return object_stats

    def segment_video(self, video_path, output_path='segmented_video.mp4', conf=0.5):
        """Segment objects ในวิดีโอ"""
        print(f"\n🎥 Segmenting video: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ ไม่สามารถเปิดวิดีโอได้")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Segment
            results = self.model(frame, verbose=False, conf=conf)

            # วาดผลลัพธ์
            annotated = results[0].plot()

            writer.write(annotated)

            frame_num += 1
            if frame_num % 30 == 0:
                print(f"\r   Frame: {frame_num}", end='')

        print(f"\r   Frame: {frame_num}")

        cap.release()
        writer.release()

        print(f"✅ บันทึกที่: {output_path}")


def main():
    print("🎭 YOLO12 - Instance Segmentation")
    print("=" * 60)

    analyzer = SegmentationAnalyzer()

    image_path = 'test_image.jpg'

    # ตัวอย่าง 1: Segment และแสดงผล
    print("\n=== ตัวอย่างที่ 1: Basic Segmentation ===")
    results = analyzer.segment_image(image_path, conf=0.5)
    results.show()

    # ตัวอย่าง 2: Crop objects
    print("\n=== ตัวอย่างที่ 2: Crop Objects ===")
    analyzer.crop_objects(image_path, output_dir='cropped_objects')

    # ตัวอย่าง 3: Colored masks
    print("\n=== ตัวอย่างที่ 3: Colored Masks ===")
    analyzer.create_colored_masks(image_path, 'colored_masks.jpg')

    # ตัวอย่าง 4: วิเคราะห์ขนาด
    print("\n=== ตัวอย่างที่ 4: Analyze Sizes ===")
    analyzer.analyze_object_sizes(image_path)

    # ตัวอย่าง 5: Segment video
    # print("\n=== ตัวอย่างที่ 5: Segment Video ===")
    # analyzer.segment_video('input.mp4', 'output_segmented.mp4')

    print("\n✅ เสร็จสิ้น!")


if __name__ == "__main__":
    main()
