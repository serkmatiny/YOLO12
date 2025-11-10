"""
ตัวอย่างที่ 6: Multi-Model Ensemble

เรียนรู้:
- ใช้หลายโมเดลร่วมกัน
- Voting mechanism
- เพิ่มความแม่นยำ
- Reduce false positives
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import Counter

class EnsembleDetector:
    """Ensemble ของหลายโมเดล YOLO12"""

    def __init__(self, model_paths, weights=None, voting='soft', iou_threshold=0.5):
        """
        Args:
            model_paths: list ของ model paths
            weights: list ของน้ำหนัก (None = เท่ากันหมด)
            voting: 'soft' หรือ 'hard'
            iou_threshold: threshold สำหรับ NMS
        """
        print(f"🔧 กำลังโหลด {len(model_paths)} โมเดล...")

        self.models = [YOLO(path) for path in model_paths]
        self.weights = weights if weights else [1.0] * len(self.models)
        self.voting = voting
        self.iou_threshold = iou_threshold

        # Normalize weights
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]

        print(f"✅ โหลดโมเดลเสร็จ!")
        print(f"   Voting: {voting}")
        print(f"   Weights: {[f'{w:.2f}' for w in self.weights]}")

    def predict(self, image, conf=0.25):
        """ทำนายด้วย ensemble"""

        # รวบรวมผลลัพธ์จากทุกโมเดล
        all_boxes = []
        all_scores = []
        all_classes = []

        for model, weight in zip(self.models, self.weights):
            results = model(image, verbose=False, conf=conf)

            if len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                scores = results[0].boxes.conf.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy()

                # ปรับ score ตาม weight
                if self.voting == 'soft':
                    scores = scores * weight

                all_boxes.append(boxes)
                all_scores.append(scores)
                all_classes.append(classes)

        if not all_boxes:
            return [], [], []

        # รวมผลลัพธ์
        all_boxes = np.vstack(all_boxes)
        all_scores = np.hstack(all_scores)
        all_classes = np.hstack(all_classes)

        # NMS (Non-Maximum Suppression)
        keep_indices = self._nms(all_boxes, all_scores, self.iou_threshold)

        final_boxes = all_boxes[keep_indices]
        final_scores = all_scores[keep_indices]
        final_classes = all_classes[keep_indices]

        return final_boxes, final_scores, final_classes

    def _nms(self, boxes, scores, iou_threshold):
        """Non-Maximum Suppression"""
        if len(boxes) == 0:
            return []

        # จัดเรียงตาม score
        indices = np.argsort(scores)[::-1]

        keep = []
        while len(indices) > 0:
            # เก็บ box ที่ score สูงสุด
            current = indices[0]
            keep.append(current)

            if len(indices) == 1:
                break

            # คำนวณ IoU กับ box อื่นๆ
            current_box = boxes[current]
            other_boxes = boxes[indices[1:]]

            ious = self._compute_iou(current_box, other_boxes)

            # เก็บเฉพาะ box ที่ IoU < threshold
            indices = indices[1:][ious < iou_threshold]

        return keep

    def _compute_iou(self, box, boxes):
        """คำนวณ IoU"""
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        area1 = (box[2] - box[0]) * (box[3] - box[1])
        area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        union = area1 + area2 - intersection

        return intersection / (union + 1e-6)

    def predict_video(self, video_path, output_path=None, conf=0.25):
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
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Predict
            boxes, scores, classes = self.predict(frame, conf=conf)

            # วาดผลลัพธ์
            for box, score, cls in zip(boxes, scores, classes):
                x1, y1, x2, y2 = map(int, box)
                label = f'{self.models[0].names[int(cls)]} {score:.2f}'

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # แสดงข้อมูล
            cv2.putText(frame, f'Frame: {frame_num} | Objects: {len(boxes)}',
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            if writer:
                writer.write(frame)

            frame_num += 1
            if frame_num % 30 == 0:
                print(f"\r   Frame: {frame_num}", end='')

        print(f"\r   Frame: {frame_num}")

        cap.release()
        if writer:
            writer.release()

        print(f"✅ เสร็จสิ้น!")
        if output_path:
            print(f"   บันทึกที่: {output_path}")


def compare_single_vs_ensemble(image_path):
    """เปรียบเทียบ single model vs ensemble"""
    print("\n📊 เปรียบเทียบ Single Model vs Ensemble")
    print("=" * 60)

    img = cv2.imread(image_path)
    if img is None:
        print("❌ ไม่พบภาพ")
        return

    # Single model
    print("\n1️⃣ Single Model (YOLO12n):")
    model_single = YOLO('yolo12n.pt')
    results_single = model_single(img, conf=0.25)
    boxes_single = len(results_single[0].boxes)
    print(f"   Detections: {boxes_single}")

    # Ensemble
    print("\n2️⃣ Ensemble (3 models):")
    ensemble = EnsembleDetector(
        model_paths=['yolo12n.pt', 'yolo12s.pt', 'yolo12m.pt'],
        voting='soft',
        iou_threshold=0.5
    )
    boxes_ens, scores_ens, classes_ens = ensemble.predict(img, conf=0.25)
    print(f"   Detections: {len(boxes_ens)}")

    # แสดงผลเปรียบเทียบ
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    # Single model
    img_single = results_single[0].plot()
    ax1.imshow(cv2.cvtColor(img_single, cv2.COLOR_BGR2RGB))
    ax1.set_title(f'Single Model\n{boxes_single} detections')
    ax1.axis('off')

    # Ensemble
    img_ens = img.copy()
    for box, score, cls in zip(boxes_ens, scores_ens, classes_ens):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_ens, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f'{model_single.names[int(cls)]} {score:.2f}'
        cv2.putText(img_ens, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    ax2.imshow(cv2.cvtColor(img_ens, cv2.COLOR_BGR2RGB))
    ax2.set_title(f'Ensemble (3 models)\n{len(boxes_ens)} detections')
    ax2.axis('off')

    plt.tight_layout()
    plt.savefig('comparison_single_vs_ensemble.png', dpi=150, bbox_inches='tight')
    print(f"\n💾 บันทึกการเปรียบเทียบที่: comparison_single_vs_ensemble.png")


def main():
    print("🎯 YOLO12 - Multi-Model Ensemble")
    print("=" * 60)

    # สร้าง ensemble detector
    ensemble = EnsembleDetector(
        model_paths=[
            'yolo12n.pt',
            'yolo12s.pt',
            'yolo12m.pt'
        ],
        weights=[0.3, 0.35, 0.35],  # น้ำหนักแต่ละโมเดล
        voting='soft',  # 'soft' หรือ 'hard'
        iou_threshold=0.5
    )

    # ตัวอย่าง 1: ตรวจจับจากภาพ
    print("\n=== ตัวอย่างที่ 1: ตรวจจับจากภาพ ===")
    image_path = 'test_image.jpg'
    boxes, scores, classes = ensemble.predict(image_path, conf=0.25)
    print(f"พบวัตถุ: {len(boxes)} ชิ้น")

    # ตัวอย่าง 2: ประมวลผลวิดีโอ
    # print("\n=== ตัวอย่างที่ 2: ประมวลผลวิดีโอ ===")
    # ensemble.predict_video('input.mp4', 'output_ensemble.mp4', conf=0.25)

    # ตัวอย่าง 3: เปรียบเทียบ
    # print("\n=== ตัวอย่างที่ 3: เปรียบเทียบ ===")
    # compare_single_vs_ensemble('test_image.jpg')

    print("\n✅ เสร็จสิ้น!")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    main()
