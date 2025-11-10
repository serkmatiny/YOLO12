"""
ตัวอย่างที่ 4: Custom Training - Train โมเดลของคุณเอง

เรียนรู้:
- เตรียม dataset จาก Roboflow
- Train YOLO12 model
- Validate และ test
- บันทึกและใช้งานโมเดล
"""

from ultralytics import YOLO
import yaml
import os
from pathlib import Path

class CustomTrainer:
    """Class สำหรับ train custom YOLO12 model"""

    def __init__(self, data_yaml, model_size='n'):
        """
        Args:
            data_yaml: path ไปยัง data.yaml
            model_size: 'n', 's', 'm', 'l', 'x'
        """
        self.data_yaml = data_yaml
        self.model = YOLO(f'yolo12{model_size}.pt')
        self.results = None

        # โหลด config
        with open(data_yaml) as f:
            self.config = yaml.safe_load(f)

        print(f"📦 โหลดโมเดล: YOLO12{model_size.upper()}")
        print(f"📊 Dataset: {self.config['nc']} classes")
        print(f"📁 Classes: {list(self.config['names'].values())}")

    def train(self, epochs=100, batch=16, imgsz=640, **kwargs):
        """Train โมเดล"""

        print(f"\n🚀 เริ่ม Training...")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch}")
        print(f"   Image size: {imgsz}")

        # Train
        self.results = self.model.train(
            data=self.data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=0,  # GPU 0

            # Optimizer
            optimizer='AdamW',
            lr0=0.01,
            lrf=0.001,

            # Augmentation
            degrees=15,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            mosaic=1.0,

            # Training settings
            patience=20,
            save=True,
            save_period=10,

            # Output
            project='runs/train',
            name='custom_model',

            **kwargs
        )

        print(f"\n✅ Training เสร็จสิ้น!")
        self._print_results()

    def _print_results(self):
        """แสดงผลลัพธ์"""
        if self.results:
            metrics = self.results.results_dict
            print(f"\n📊 ผลลัพธ์:")
            print(f"   mAP50-95: {metrics.get('metrics/mAP50-95(B)', 0):.3f}")
            print(f"   mAP50: {metrics.get('metrics/mAP50(B)', 0):.3f}")
            print(f"   Precision: {metrics.get('metrics/precision(B)', 0):.3f}")
            print(f"   Recall: {metrics.get('metrics/recall(B)', 0):.3f}")

    def validate(self):
        """Validate โมเดล"""
        print(f"\n🔍 Validating...")

        metrics = self.model.val()

        print(f"\n📊 Validation Results:")
        print(f"   mAP50-95: {metrics.box.map:.3f}")
        print(f"   mAP50: {metrics.box.map50:.3f}")
        print(f"   mAP75: {metrics.box.map75:.3f}")

        # Per-class metrics
        print(f"\n📋 Per-class mAP50:")
        for i, name in enumerate(metrics.names.values()):
            print(f"   {name:20s}: {metrics.box.maps[i]:.3f}")

        return metrics

    def test_on_images(self, test_dir, conf=0.5):
        """ทดสอบกับภาพจริง"""
        print(f"\n🖼️ Testing on images...")

        test_path = Path(test_dir)
        if not test_path.exists():
            print(f"❌ ไม่พบโฟลเดอร์: {test_dir}")
            return

        # หาไฟล์ภาพ
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(test_path.glob(ext))

        print(f"   พบภาพ: {len(image_files)} ภาพ")

        # ตรวจจับ
        results = self.model(list(image_files), conf=conf)

        # แสดงผลลัพธ์
        output_dir = Path('test_results')
        output_dir.mkdir(exist_ok=True)

        total_detections = 0
        for i, r in enumerate(results):
            num_detections = len(r.boxes)
            total_detections += num_detections

            # บันทึก
            output_path = output_dir / f'result_{i:03d}.jpg'
            r.save(str(output_path))

            print(f"   ภาพ {i+1}: พบ {num_detections} วัตถุ")

        print(f"\n   รวมทั้งหมด: {total_detections} วัตถุ")
        print(f"   เฉลี่ยต่อภาพ: {total_detections/len(results):.1f} วัตถุ")
        print(f"   บันทึกที่: {output_dir}")

    def export(self, format='onnx'):
        """Export โมเดล"""
        print(f"\n📦 Exporting to {format.upper()}...")

        self.model.export(format=format)

        print(f"✅ Export สำเร็จ!")


def create_sample_dataset():
    """สร้าง sample dataset สำหรับทดสอบ"""
    print("📁 สร้าง sample dataset...")

    # สร้างโครงสร้างโฟลเดอร์
    base_dir = Path('sample_dataset')
    for split in ['train', 'val']:
        (base_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (base_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # สร้าง data.yaml
    data_config = {
        'path': str(base_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {
            0: 'class1',
            1: 'class2',
            2: 'class3'
        },
        'nc': 3
    }

    with open(base_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_config, f)

    print(f"✅ สร้าง dataset ที่: {base_dir}")
    print(f"⚠️ กรุณาเพิ่มภาพและ labels ในโฟลเดอร์")

    return base_dir / 'data.yaml'


def main():
    print("🎓 YOLO12 - Custom Training")
    print("=" * 60)

    # ตัวเลือก 1: ใช้ Roboflow dataset
    # เปลี่ยนเป็น path ของคุณ
    data_yaml = 'path/to/your/data.yaml'

    # ตัวเลือก 2: สร้าง sample dataset
    if not os.path.exists(data_yaml):
        print("\n⚠️ ไม่พบ data.yaml")
        print("📝 คุณสามารถ:")
        print("   1. ดาวน์โหลด dataset จาก Roboflow")
        print("   2. สร้าง sample dataset (ต้องเพิ่มภาพเอง)")

        choice = input("\nสร้าง sample dataset? (y/n): ")
        if choice.lower() == 'y':
            data_yaml = create_sample_dataset()
            print("\n⚠️ กรุณาเพิ่มภาพและ labels ก่อน train")
            return

    # สร้าง trainer
    trainer = CustomTrainer(
        data_yaml=data_yaml,
        model_size='s'  # n, s, m, l, x
    )

    # Train
    print("\n" + "=" * 60)
    trainer.train(
        epochs=50,
        batch=16,
        imgsz=640,
    )

    # Validate
    print("\n" + "=" * 60)
    trainer.validate()

    # Test on images
    print("\n" + "=" * 60)
    test_dir = 'test_images/'
    if os.path.exists(test_dir):
        trainer.test_on_images(test_dir, conf=0.5)

    # Export
    print("\n" + "=" * 60)
    choice = input("Export โมเดล? (y/n): ")
    if choice.lower() == 'y':
        trainer.export(format='onnx')

    print("\n" + "=" * 60)
    print("✅ เสร็จสิ้นทุกขั้นตอน!")
    print(f"\n📂 ผลลัพธ์:")
    print(f"   Weights: runs/train/custom_model/weights/best.pt")
    print(f"   Results: runs/train/custom_model/")


if __name__ == "__main__":
    main()
