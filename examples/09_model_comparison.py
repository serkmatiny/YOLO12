"""
ตัวอย่างที่ 9: Model Comparison - เปรียบเทียบโมเดล

เรียนรู้:
- เปรียบเทียบ YOLO12 รุ่นต่างๆ
- วัด performance (speed, accuracy)
- สร้างรายงานเปรียบเทียบ
- เลือกโมเดลที่เหมาะสม
"""

from ultralytics import YOLO
import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
from pathlib import Path
import json

class ModelComparator:
    """เปรียบเทียบโมเดล YOLO12"""

    def __init__(self, model_names=None):
        if model_names is None:
            model_names = ['yolo12n.pt', 'yolo12s.pt', 'yolo12m.pt']

        print(f"🔧 กำลังโหลด {len(model_names)} โมเดล...")
        self.models = {}
        self.model_names = model_names

        for name in model_names:
            print(f"   โหลด {name}...")
            self.models[name] = YOLO(name)

        print(f"✅ โหลดเสร็จทั้งหมด!")

    def benchmark_speed(self, image_path, runs=100, warmup=10):
        """วัดความเร็วของแต่ละโมเดล"""
        print(f"\n⚡ Benchmarking Speed ({runs} runs)...")

        image = cv2.imread(image_path)
        if image is None:
            print("❌ ไม่พบภาพ")
            return

        results = {}

        for name, model in self.models.items():
            print(f"\n   Testing {name}...")

            # Warmup
            for _ in range(warmup):
                _ = model(image, verbose=False)

            # Benchmark
            times = []
            for _ in range(runs):
                start = time.time()
                _ = model(image, verbose=False)
                elapsed = time.time() - start
                times.append(elapsed * 1000)  # แปลงเป็น ms

            results[name] = {
                'mean_ms': np.mean(times),
                'std_ms': np.std(times),
                'min_ms': np.min(times),
                'max_ms': np.max(times),
                'fps': 1000 / np.mean(times)
            }

            print(f"      Mean: {results[name]['mean_ms']:.2f} ms")
            print(f"      FPS: {results[name]['fps']:.1f}")

        return results

    def benchmark_accuracy(self, data_yaml):
        """วัดความแม่นยำของแต่ละโมเดล"""
        print(f"\n🎯 Benchmarking Accuracy...")

        results = {}

        for name, model in self.models.items():
            print(f"\n   Validating {name}...")

            metrics = model.val(data=data_yaml, verbose=False)

            results[name] = {
                'mAP50-95': float(metrics.box.map),
                'mAP50': float(metrics.box.map50),
                'mAP75': float(metrics.box.map75),
                'precision': float(metrics.box.mp),
                'recall': float(metrics.box.mr)
            }

            print(f"      mAP50-95: {results[name]['mAP50-95']:.3f}")
            print(f"      mAP50: {results[name]['mAP50']:.3f}")

        return results

    def compare_on_images(self, test_images, conf=0.5):
        """เปรียบเทียบผลลัพธ์บนภาพจริง"""
        print(f"\n📸 เปรียบเทียบบนภาพ {len(test_images)} ภาพ...")

        comparison = {}

        for img_path in test_images:
            img_name = Path(img_path).name
            comparison[img_name] = {}

            for name, model in self.models.items():
                results = model(img_path, verbose=False, conf=conf)
                num_detections = len(results[0].boxes)

                comparison[img_name][name] = {
                    'detections': num_detections,
                    'classes': results[0].boxes.cls.tolist() if num_detections > 0 else []
                }

            print(f"   {img_name}:")
            for name in self.model_names:
                print(f"      {name}: {comparison[img_name][name]['detections']} objects")

        return comparison

    def create_comparison_report(self, speed_results, accuracy_results=None, output_dir='comparison_report'):
        """สร้างรายงานเปรียบเทียบ"""
        print(f"\n📊 สร้างรายงาน...")

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        # 1. สร้างกราฟเปรียบเทียบความเร็ว
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 1.1 Speed comparison
        ax = axes[0, 0]
        models = list(speed_results.keys())
        speeds = [speed_results[m]['mean_ms'] for m in models]
        bars = ax.bar(range(len(models)), speeds, color='skyblue')
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.replace('.pt', '') for m in models], rotation=45)
        ax.set_ylabel('Inference Time (ms)')
        ax.set_title('Speed Comparison (Lower is Better)')
        ax.grid(axis='y', alpha=0.3)

        # เพิ่ม labels
        for i, (bar, speed) in enumerate(zip(bars, speeds)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f'{speed:.1f}ms', ha='center', va='bottom')

        # 1.2 FPS comparison
        ax = axes[0, 1]
        fps = [speed_results[m]['fps'] for m in models]
        bars = ax.bar(range(len(models)), fps, color='lightgreen')
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.replace('.pt', '') for m in models], rotation=45)
        ax.set_ylabel('FPS')
        ax.set_title('FPS Comparison (Higher is Better)')
        ax.grid(axis='y', alpha=0.3)

        for i, (bar, f) in enumerate(zip(bars, fps)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{f:.1f}', ha='center', va='bottom')

        # 1.3 Accuracy comparison (ถ้ามี)
        if accuracy_results:
            ax = axes[1, 0]
            metrics = ['mAP50-95', 'mAP50', 'mAP75']
            x = np.arange(len(metrics))
            width = 0.25

            for i, model in enumerate(models):
                values = [accuracy_results[model][m] for m in metrics]
                ax.bar(x + i*width, values, width, label=model.replace('.pt', ''))

            ax.set_xlabel('Metrics')
            ax.set_ylabel('Score')
            ax.set_title('Accuracy Comparison')
            ax.set_xticks(x + width)
            ax.set_xticklabels(metrics)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)

            # Speed vs Accuracy
            ax = axes[1, 1]
            for model in models:
                x_val = speed_results[model]['mean_ms']
                y_val = accuracy_results[model]['mAP50-95']
                ax.scatter(x_val, y_val, s=200, alpha=0.6)
                ax.annotate(model.replace('.pt', ''), (x_val, y_val),
                           xytext=(5, 5), textcoords='offset points')

            ax.set_xlabel('Inference Time (ms)')
            ax.set_ylabel('mAP50-95')
            ax.set_title('Speed vs Accuracy Trade-off')
            ax.grid(True, alpha=0.3)

        else:
            # ซ่อนกราฟที่ไม่ใช้
            axes[1, 0].axis('off')
            axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig(output_dir / 'comparison.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 2. สร้างรายงาน JSON
        report = {
            'speed': speed_results,
            'accuracy': accuracy_results if accuracy_results else {}
        }

        with open(output_dir / 'report.json', 'w') as f:
            json.dump(report, f, indent=2)

        # 3. สร้างรายงาน text
        with open(output_dir / 'report.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("YOLO12 Model Comparison Report\n")
            f.write("=" * 70 + "\n\n")

            # Speed
            f.write("Speed Benchmarks:\n")
            f.write("-" * 70 + "\n")
            f.write(f"{'Model':<15} {'Mean (ms)':<12} {'FPS':<10} {'Min (ms)':<12} {'Max (ms)':<12}\n")
            f.write("-" * 70 + "\n")

            for model in models:
                s = speed_results[model]
                f.write(f"{model:<15} {s['mean_ms']:<12.2f} {s['fps']:<10.1f} "
                       f"{s['min_ms']:<12.2f} {s['max_ms']:<12.2f}\n")

            # Accuracy
            if accuracy_results:
                f.write("\n\nAccuracy Metrics:\n")
                f.write("-" * 70 + "\n")
                f.write(f"{'Model':<15} {'mAP50-95':<12} {'mAP50':<12} {'mAP75':<12} "
                       f"{'Precision':<12} {'Recall':<12}\n")
                f.write("-" * 70 + "\n")

                for model in models:
                    a = accuracy_results[model]
                    f.write(f"{model:<15} {a['mAP50-95']:<12.3f} {a['mAP50']:<12.3f} "
                           f"{a['mAP75']:<12.3f} {a['precision']:<12.3f} {a['recall']:<12.3f}\n")

            # Recommendations
            f.write("\n\nRecommendations:\n")
            f.write("-" * 70 + "\n")

            fastest_model = min(speed_results, key=lambda x: speed_results[x]['mean_ms'])
            f.write(f"⚡ Fastest Model: {fastest_model}\n")
            f.write(f"   → Best for: Real-time applications, edge devices\n\n")

            if accuracy_results:
                most_accurate = max(accuracy_results, key=lambda x: accuracy_results[x]['mAP50-95'])
                f.write(f"🎯 Most Accurate Model: {most_accurate}\n")
                f.write(f"   → Best for: Production, high accuracy requirements\n\n")

                # Best balanced
                scores = {}
                for model in models:
                    # Normalize metrics (0-1)
                    speed_score = 1 - (speed_results[model]['mean_ms'] / max(s['mean_ms'] for s in speed_results.values()))
                    accuracy_score = accuracy_results[model]['mAP50-95']
                    scores[model] = (speed_score + accuracy_score) / 2

                balanced_model = max(scores, key=scores.get)
                f.write(f"⚖️ Best Balanced Model: {balanced_model}\n")
                f.write(f"   → Best for: General purpose, good trade-off\n")

        print(f"✅ รายงานบันทึกที่: {output_dir}/")
        print(f"   - comparison.png")
        print(f"   - report.json")
        print(f"   - report.txt")


def main():
    print("📊 YOLO12 - Model Comparison")
    print("=" * 70)

    # สร้าง comparator
    comparator = ModelComparator(
        model_names=['yolo12n.pt', 'yolo12s.pt', 'yolo12m.pt']
    )

    # Benchmark 1: Speed
    print("\n" + "=" * 70)
    speed_results = comparator.benchmark_speed(
        image_path='test_image.jpg',
        runs=100,
        warmup=10
    )

    # Benchmark 2: Accuracy (ถ้ามี validation dataset)
    # print("\n" + "=" * 70)
    # accuracy_results = comparator.benchmark_accuracy('data.yaml')

    # Benchmark 3: เปรียบเทียบบนภาพจริง
    print("\n" + "=" * 70)
    test_images = ['test1.jpg', 'test2.jpg', 'test3.jpg']
    # comparison = comparator.compare_on_images(test_images, conf=0.5)

    # สร้างรายงาน
    print("\n" + "=" * 70)
    comparator.create_comparison_report(
        speed_results=speed_results,
        accuracy_results=None,  # หรือ accuracy_results ถ้ามี
        output_dir='comparison_report'
    )

    print("\n✅ เสร็จสิ้น!")
    print("\n📝 สรุป:")
    print("   - Speed benchmark: ✅")
    print("   - Accuracy benchmark: ⏭️ (ต้องมี validation dataset)")
    print("   - Report: ✅")


if __name__ == "__main__":
    main()
