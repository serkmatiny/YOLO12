# ⚡ Performance Tuning Guide - ปรับจูน YOLO12 ให้เร็วสุดๆ

> **"Speed is everything. If you're not fast, you're last!"** - Ricky Bobby (Talladega Nights)

---

## 📋 สารบัญ

1. [🎯 เป้าหมายการ Tuning](#-เป้าหมายการ-tuning)
2. [🔍 การวัดประสิทธิภาพ](#-การวัดประสิทธิภาพ)
3. [⚡ Inference Optimization](#-inference-optimization)
4. [🏋️ Training Optimization](#️-training-optimization)
5. [💾 Memory Optimization](#-memory-optimization)
6. [🖥️ Hardware Optimization](#️-hardware-optimization)
7. [📊 Benchmarking](#-benchmarking)
8. [🎯 Real-world Scenarios](#-real-world-scenarios)

---

## 🎯 เป้าหมายการ Tuning

### Trade-off Triangle

```
         Accuracy (ความแม่นยำ)
                /\
               /  \
              /    \
             /      \
            /        \
           /  ⚖️ ⚖️  \
          /            \
         /______________\
    Speed              Memory
  (ความเร็ว)        (การใช้หน่วยความจำ)
```

**กฎทอง:** คุณเลือกได้แค่ 2 ใน 3!
- 🚀 **เร็ว + แม่น** = ใช้ memory เยอะ
- 💾 **เร็ว + ประหยัด memory** = แม่นน้อย
- 🎯 **แม่น + ประหยัด memory** = ช้า

**มุกตลก:**
> "เหมือนร้านอาหาร: อร่อย, ถูก, เร็ว - เลือกได้แค่ 2 อย่าง! 🍕"

---

## 🔍 การวัดประสิทธิภาพ

### Metrics ที่สำคัญ

```python
import time
import psutil
import torch
from ultralytics import YOLO

class PerformanceMonitor:
    """วัดประสิทธิภาพแบบละเอียด"""

    def __init__(self):
        self.metrics = {
            'inference_time': [],
            'preprocessing_time': [],
            'postprocessing_time': [],
            'total_time': [],
            'fps': [],
            'memory_used': [],
            'gpu_memory': []
        }

    def measure_inference(self, model, image, warmup=10, runs=100):
        """วัดเวลา inference"""

        # Warm up (สำคัญ! GPU ต้องอุ่นเครื่องก่อน)
        for _ in range(warmup):
            _ = model(image, verbose=False)

        # Benchmark
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            results = model(image, verbose=False)
            end = time.perf_counter()
            times.append(end - start)

        # คำนวณสถิติ
        import numpy as np
        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        fps = 1 / avg_time

        print(f"📊 Performance Metrics:")
        print(f"   Average: {avg_time*1000:.2f} ms")
        print(f"   Std Dev: {std_time*1000:.2f} ms")
        print(f"   Min:     {min_time*1000:.2f} ms")
        print(f"   Max:     {max_time*1000:.2f} ms")
        print(f"   FPS:     {fps:.2f}")

        return {
            'avg': avg_time,
            'std': std_time,
            'fps': fps
        }

    def measure_memory(self):
        """วัดการใช้ memory"""
        # CPU memory
        mem = psutil.virtual_memory()
        cpu_memory_gb = mem.used / 1e9

        # GPU memory
        if torch.cuda.is_available():
            gpu_memory_gb = torch.cuda.memory_allocated(0) / 1e9
        else:
            gpu_memory_gb = 0

        print(f"💾 Memory Usage:")
        print(f"   CPU: {cpu_memory_gb:.2f} GB")
        print(f"   GPU: {gpu_memory_gb:.2f} GB")

        return {
            'cpu': cpu_memory_gb,
            'gpu': gpu_memory_gb
        }

    def profile_model(self, model, image):
        """Profile แยกแต่ละส่วน"""
        import torch.profiler as profiler

        with profiler.profile(
            activities=[
                profiler.ProfilerActivity.CPU,
                profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
        ) as prof:
            results = model(image)

        # แสดงผล
        print(prof.key_averages().table(
            sort_by="cuda_time_total", row_limit=10
        ))


# ใช้งาน
monitor = PerformanceMonitor()
model = YOLO('yolo12n.pt')

# วัด inference
metrics = monitor.measure_inference(model, 'test.jpg', runs=100)

# วัด memory
mem = monitor.measure_memory()

# Profile
monitor.profile_model(model, 'test.jpg')
```

---

## ⚡ Inference Optimization

### Level 1: Basic Optimization (เพิ่มความเร็ว 2x)

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# ❌ แย่
results = model('image.jpg')

# ✅ ดีขึ้น: ปิด verbose
results = model('image.jpg', verbose=False)

# ✅ ดีกว่า: ใช้ GPU
results = model('image.jpg', device=0, verbose=False)

# 🏆 ดีที่สุด: Half-precision + GPU
results = model('image.jpg', device=0, half=True, verbose=False)
```

**ผลลัพธ์:**
```
Base:        10.0 ms
+ verbose:   9.5 ms  (5% เร็วขึ้น)
+ GPU:       2.5 ms  (4x เร็วขึ้น)
+ half:      1.2 ms  (8.3x เร็วขึ้น!) 🚀
```

---

### Level 2: Model Optimization (เพิ่มความเร็ว 5x)

```python
from ultralytics import YOLO

# 1. เลือกโมเดลที่เหมาะสม
models = {
    'yolo12n': 'เร็วสุด, แม่นน้อย',
    'yolo12s': 'เร็ว, สมดุล',
    'yolo12m': 'สมดุล (แนะนำ)',
    'yolo12l': 'แม่น, ช้าหน่อย',
    'yolo12x': 'แม่นสุด, ช้าสุด'
}

# สำหรับ real-time → ใช้ n หรือ s
model = YOLO('yolo12n.pt')

# 2. ปรับขนาดภาพ
# ยิ่งเล็ก ยิ่งเร็ว!
results = model('image.jpg', imgsz=416)  # แทน 640

# 3. ลด max detections
results = model('image.jpg', max_det=100)  # จาก 300

# 4. ใช้ classes ที่ต้องการเท่านั้น
results = model('image.jpg', classes=[0, 2])  # person, car

# 5. เพิ่ม confidence threshold
results = model('image.jpg', conf=0.5)  # ลดการประมวลผล
```

**ตารางเปรียบเทียบ:**

| Model | Size | Speed (ms) | mAP | Use Case |
|-------|------|------------|-----|----------|
| yolo12n | 6 MB | **1.2** | 37.3 | Real-time, Edge |
| yolo12s | 22 MB | **2.5** | 40.1 | Webcam, Mobile |
| yolo12m | 50 MB | **5.8** | 45.0 | General purpose |
| yolo12l | 88 MB | **9.2** | 47.5 | High accuracy |
| yolo12x | 136 MB | **15.4** | 49.1 | Best accuracy |

---

### Level 3: Export Optimization (เพิ่มความเร็ว 10x)

**3.1 ONNX Export**

```python
from ultralytics import YOLO

# Export to ONNX
model = YOLO('yolo12n.pt')
model.export(
    format='onnx',
    dynamic=False,  # Fixed input size = เร็วกว่า
    simplify=True,  # Simplify graph
    opset=12
)

# ใช้ ONNX Runtime
import onnxruntime as ort

session = ort.InferenceSession('yolo12n.onnx', providers=['CUDAExecutionProvider'])

# Inference
import cv2
import numpy as np

img = cv2.imread('test.jpg')
img = cv2.resize(img, (640, 640))
img = img.transpose(2, 0, 1)  # HWC → CHW
img = np.expand_dims(img, 0)  # Add batch dim
img = img.astype(np.float32) / 255.0

outputs = session.run(None, {'images': img})
```

**ผลลัพธ์:** เร็วขึ้น ~20-30%

---

**3.2 TensorRT Export (NVIDIA GPU only)**

```python
from ultralytics import YOLO

# Export to TensorRT
model = YOLO('yolo12n.pt')
model.export(
    format='engine',  # TensorRT
    half=True,        # FP16
    device=0,
    workspace=4,      # GB
    verbose=False
)

# ใช้งาน
model_trt = YOLO('yolo12n.engine')
results = model_trt('test.jpg')
```

**ผลลัพธ์:** เร็วขึ้น ~5-10x! 🚀

**Benchmark:**
```
PyTorch (FP32):  10.5 ms
PyTorch (FP16):   4.2 ms
ONNX:             3.8 ms
TensorRT (FP16):  1.2 ms  ← เร็วที่สุด! ⚡
```

---

**3.3 Other Export Formats**

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# TFLite (Mobile, Edge)
model.export(format='tflite')

# CoreML (iOS, macOS)
model.export(format='coreml')

# OpenVINO (Intel)
model.export(format='openvino')

# NCNN (Mobile)
model.export(format='ncnn')
```

---

### Level 4: Advanced Optimization

**4.1 Batch Processing**

```python
from ultralytics import YOLO
import glob

model = YOLO('yolo12n.pt')

# ❌ ช้า: Sequential
images = glob.glob('images/*.jpg')
for img in images:
    results = model(img)

# ✅ เร็ว: Batch
results = model(images)  # เร็วกว่า 3-5x!

# 🏆 เร็วที่สุด: Batch + optimize
results = model(
    images,
    batch=16,  # ขึ้นกับ GPU memory
    half=True,
    device=0,
    verbose=False
)
```

---

**4.2 Multi-GPU Inference**

```python
import torch
from ultralytics import YOLO

# DataParallel (ง่าย)
model = YOLO('yolo12n.pt')
model.model = torch.nn.DataParallel(model.model)

# หรือ manual distribution
import multiprocessing as mp

def worker(gpu_id, image_queue, result_queue):
    model = YOLO('yolo12n.pt')
    model.to(f'cuda:{gpu_id}')

    while True:
        img = image_queue.get()
        if img is None:
            break

        results = model(img, device=gpu_id)
        result_queue.put(results)

# ใช้งาน 4 GPUs
num_gpus = 4
image_queue = mp.Queue()
result_queue = mp.Queue()

workers = []
for i in range(num_gpus):
    p = mp.Process(target=worker, args=(i, image_queue, result_queue))
    p.start()
    workers.append(p)

# แจกงาน
images = glob.glob('images/*.jpg')
for img in images:
    image_queue.put(img)

# Stop
for _ in range(num_gpus):
    image_queue.put(None)
for p in workers:
    p.join()
```

---

**4.3 Asynchronous Inference**

```python
import asyncio
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

async def async_predict(image_path):
    """Async inference"""
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        None,
        lambda: model(image_path, verbose=False)
    )
    return results

# ใช้งาน
async def main():
    images = ['img1.jpg', 'img2.jpg', 'img3.jpg']

    # ประมวลผลพร้อมกัน
    results = await asyncio.gather(*[
        async_predict(img) for img in images
    ])

    return results

# Run
results = asyncio.run(main())
```

---

## 🏋️ Training Optimization

### Level 1: Basic Training Optimization

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

results = model.train(
    data='data.yaml',
    epochs=100,

    # Basic optimization
    batch=16,         # ใหญ่ที่สุดที่ GPU รับได้
    imgsz=640,        # หรือ 416 ถ้าต้องการเร็ว
    device=0,         # GPU
    workers=8,        # CPU cores สำหรับ data loading

    # Cache images (เร็วขึ้น 30-40%!)
    cache=True,       # 'ram' หรือ 'disk'

    # Mixed precision (เร็วขึ้น 2x!)
    amp=True,         # Automatic Mixed Precision

    # Faster but less accurate
    patience=20,      # Early stopping
    plots=False,      # ปิด plots ระหว่าง train
    val=True,         # Validate ทุก epoch
)
```

---

### Level 2: Data Loading Optimization

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

results = model.train(
    data='data.yaml',

    # Data loading
    workers=8,           # เพิ่มจำนวน workers
    cache=True,          # Cache ภาพทั้งหมด

    # Prefetch
    # (built-in ใน ultralytics)

    # Pin memory
    # (built-in ใน ultralytics)
)
```

**เคล็ดลับ:**
- SSD > HDD (10x เร็วกว่า!)
- NVMe SSD > SATA SSD (2x เร็วกว่า!)
- RAM > Disk (100x เร็วกว่า!)

---

### Level 3: Distributed Training

**3.1 Single-node Multi-GPU**

```bash
# DDP (DistributedDataParallel)
python -m torch.distributed.run \
    --nproc_per_node 4 \
    train.py --batch 64 --device 0,1,2,3
```

```python
# train.py
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

results = model.train(
    data='data.yaml',
    epochs=100,
    batch=64,  # จะแบ่ง 64/4 = 16 per GPU
    device='0,1,2,3'  # 4 GPUs
)
```

**ผลลัพธ์:** เร็วขึ้น ~3.5x (บน 4 GPUs)

---

**3.2 Multi-node Multi-GPU**

```bash
# Node 1 (Master)
MASTER_ADDR=node1.example.com \
MASTER_PORT=29500 \
NODE_RANK=0 \
python -m torch.distributed.run \
    --nproc_per_node=4 \
    --nnodes=2 \
    train.py

# Node 2 (Worker)
MASTER_ADDR=node1.example.com \
MASTER_PORT=29500 \
NODE_RANK=1 \
python -m torch.distributed.run \
    --nproc_per_node=4 \
    --nnodes=2 \
    train.py
```

---

### Level 4: Hyperparameter Optimization

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Auto hyperparameter tuning
model.tune(
    data='data.yaml',
    epochs=30,       # epochs สำหรับแต่ละ trial
    iterations=300,  # จำนวน trials
    optimizer='AdamW',
    plots=False,
    save=False,
    val=False
)
```

**มุกตลก:**
> "Hyperparameter tuning เหมือนปรับรส - ลองๆ ไปจนกว่าจะอร่อย! 🍜"

---

## 💾 Memory Optimization

### Technique 1: Gradient Accumulation

เหมาะกับ: GPU memory น้อย แต่อยากใช้ batch size ใหญ่

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# แทนที่จะใช้ batch=64 (GPU ไม่พอ)
# ใช้ batch=16 แต่ accumulate 4 ครั้ง
# = batch=64 แบบจำลอง!

results = model.train(
    data='data.yaml',
    batch=16,            # Actual batch
    # accumulate=4,      # Total = 16*4 = 64
                         # (ไม่มี parameter นี้ใน ultralytics โดยตรง)

    # Alternative: ลด batch + เพิ่ม epochs
    epochs=400,          # จาก 100
)
```

---

### Technique 2: Mixed Precision Training

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

results = model.train(
    data='data.yaml',
    amp=True  # Automatic Mixed Precision
)

# ประหยัด memory ~40-50%!
# เร็วขึ้น ~50-100%!
```

---

### Technique 3: Gradient Checkpointing

```python
# แก้โค้ดใน ultralytics (advanced)
import torch.utils.checkpoint as checkpoint

class CheckpointedBackbone(nn.Module):
    def forward(self, x):
        return checkpoint.checkpoint(
            self.original_forward,
            x,
            preserve_rng_state=True
        )

# ประหยัด memory ~30-50%
# แต่ช้าลง ~20%
```

---

### Technique 4: Clear Cache

```python
import torch
import gc

# ระหว่าง training
def on_epoch_end():
    torch.cuda.empty_cache()
    gc.collect()

# ใน training loop
model = YOLO('yolo12n.pt')
for epoch in range(100):
    # train...

    # ล้าง memory
    on_epoch_end()
```

---

## 🖥️ Hardware Optimization

### GPU Optimization

**1. GPU Selection**

```python
import torch

# แสดง GPUs ทั้งหมด
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    props = torch.cuda.get_device_properties(i)
    print(f"  Memory: {props.total_memory / 1e9:.2f} GB")
    print(f"  Compute: {props.major}.{props.minor}")

# เลือก GPU ที่ดีที่สุด
# - Compute capability สูง
# - Memory เยอะ
# - ว่างที่สุด
```

**2. CUDA Optimization**

```bash
# ติดตั้ง CUDA toolkit
# https://developer.nvidia.com/cuda-toolkit

# ตรวจสอบเวอร์ชัน
nvcc --version
nvidia-smi

# ติดตั้ง PyTorch ที่ตรงกับ CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**3. cuDNN Optimization**

```python
import torch.backends.cudnn as cudnn

# Benchmark เพื่อหา algorithm ที่เร็วที่สุด
cudnn.benchmark = True

# แต่ถ้า input size เปลี่ยนบ่อย ใช้
# cudnn.benchmark = False
```

---

### CPU Optimization

**1. Thread Optimization**

```python
import torch

# ตั้งจำนวน threads
torch.set_num_threads(8)

# หรือ
import os
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
```

**2. Data Loading Workers**

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

results = model.train(
    data='data.yaml',
    workers=8,  # = CPU cores (หรือ cores-1)
)
```

**กฎทอง:**
- workers = CPU cores (สำหรับ data loading)
- threads = CPU cores (สำหรับ computation)

---

### Storage Optimization

**1. SSD vs HDD**

```
HDD:      ~100 MB/s   → เวลาโหลด dataset: ช้า!
SATA SSD: ~550 MB/s   → เร็วขึ้น 5x
NVMe SSD: ~3500 MB/s  → เร็วขึ้น 35x! 🚀
```

**2. RAM Cache**

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Cache dataset ใน RAM
results = model.train(
    data='data.yaml',
    cache='ram'  # เร็วสุด!
)
```

**3. Filesystem**

```bash
# Linux: ใช้ ext4 หรือ xfs
# Windows: ใช้ NTFS
# macOS: ใช้ APFS

# Avoid: FAT32, exFAT (ช้า!)
```

---

## 📊 Benchmarking

### Complete Benchmark Suite

```python
import time
import torch
import psutil
from ultralytics import YOLO
import pandas as pd

class CompleteBenchmark:
    """Benchmark ครบทุกอย่าง"""

    def __init__(self):
        self.results = []

    def benchmark_model(self, model_name, image_path, runs=100):
        """Benchmark โมเดลเดียว"""
        model = YOLO(f'{model_name}.pt')

        # Warm up
        for _ in range(10):
            _ = model(image_path, verbose=False)

        # Benchmark
        times = []
        mem_before = torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0

        for _ in range(runs):
            start = time.perf_counter()
            results = model(image_path, verbose=False)
            end = time.perf_counter()
            times.append(end - start)

        mem_after = torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0

        # สถิติ
        import numpy as np
        avg_time = np.mean(times)
        fps = 1 / avg_time
        memory_mb = (mem_after - mem_before) / 1e6

        return {
            'model': model_name,
            'avg_ms': avg_time * 1000,
            'fps': fps,
            'memory_mb': memory_mb
        }

    def benchmark_all_models(self, image_path='test.jpg'):
        """Benchmark ทุกโมเดล"""
        models = ['yolo12n', 'yolo12s', 'yolo12m', 'yolo12l', 'yolo12x']

        for model_name in models:
            print(f"Benchmarking {model_name}...")
            result = self.benchmark_model(model_name, image_path)
            self.results.append(result)

        # สร้าง DataFrame
        df = pd.DataFrame(self.results)
        print("\n📊 Benchmark Results:")
        print(df.to_string(index=False))

        return df

    def benchmark_optimizations(self, model_name='yolo12n', image_path='test.jpg'):
        """Benchmark optimizations ต่างๆ"""
        model = YOLO(f'{model_name}.pt')

        configs = [
            {'name': 'Baseline', 'device': 'cpu', 'half': False},
            {'name': 'GPU', 'device': 0, 'half': False},
            {'name': 'GPU + FP16', 'device': 0, 'half': True},
        ]

        results = []
        for config in configs:
            # Warm up
            for _ in range(10):
                _ = model(image_path, **{k:v for k,v in config.items() if k != 'name'}, verbose=False)

            # Benchmark
            times = []
            for _ in range(100):
                start = time.perf_counter()
                _ = model(image_path, **{k:v for k,v in config.items() if k != 'name'}, verbose=False)
                end = time.perf_counter()
                times.append(end - start)

            avg_time = np.mean(times)
            results.append({
                'config': config['name'],
                'avg_ms': avg_time * 1000,
                'fps': 1 / avg_time
            })

        df = pd.DataFrame(results)
        print("\n⚡ Optimization Benchmark:")
        print(df.to_string(index=False))

        return df


# ใช้งาน
benchmark = CompleteBenchmark()

# Benchmark ทุกโมเดล
df_models = benchmark.benchmark_all_models('test.jpg')

# Benchmark optimizations
df_opt = benchmark.benchmark_optimizations('yolo12n', 'test.jpg')

# บันทึกผล
df_models.to_csv('benchmark_models.csv', index=False)
df_opt.to_csv('benchmark_optimizations.csv', index=False)
```

---

## 🎯 Real-world Scenarios

### Scenario 1: Real-time Webcam (30+ FPS)

```python
from ultralytics import YOLO
import cv2

model = YOLO('yolo12n.pt')  # เล็กสุด = เร็วสุด

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Optimize!
    results = model(
        frame,
        imgsz=416,      # เล็กกว่า default
        device=0,       # GPU
        half=True,      # FP16
        conf=0.5,       # สูงหน่อย → ลด false positives
        verbose=False
    )

    # แสดงผล
    annotated = results[0].plot()
    cv2.imshow('YOLO', annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

**ผลลัพธ์:** 60+ FPS บน RTX 3060

---

### Scenario 2: High-accuracy Analysis (ช้าก็ได้ แต่แม่นสุด)

```python
from ultralytics import YOLO

# ใช้โมเดลใหญ่สุด
model = YOLO('yolo12x.pt')

results = model(
    'image.jpg',
    imgsz=1280,       # ใหญ่สุด
    conf=0.25,        # ต่ำ → เจอทุกอย่าง
    iou=0.45,         # default
    device=0,
    half=False,       # FP32 = แม่นสุด
    augment=True,     # TTA
    verbose=True
)

# บันทึกผลลัพธ์
results[0].save('result_high_quality.jpg')
```

---

### Scenario 3: Production API (สมดุล)

```python
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI()

# โหลดโมเดลครั้งเดียว (startup)
model = YOLO('yolo12m.pt')  # สมดุล
model.to('cuda:0')

# Export เป็น TensorRT (optional, เร็วสุด)
# model = YOLO('yolo12m.engine')

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # อ่านภาพ
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Inference
    results = model(
        img,
        device=0,
        half=True,
        conf=0.5,
        verbose=False
    )

    # Response
    detections = []
    for box in results[0].boxes:
        detections.append({
            'class': model.names[int(box.cls[0])],
            'confidence': float(box.conf[0]),
            'bbox': box.xyxy[0].tolist()
        })

    return {'detections': detections}
```

---

## 🎯 บทสรุป: Optimization Checklist

### ✅ Inference Optimization
- [ ] ใช้โมเดลเล็ก (yolo12n/s)
- [ ] ใช้ GPU (`device=0`)
- [ ] ใช้ Half-precision (`half=True`)
- [ ] ลดขนาดภาพ (`imgsz=416`)
- [ ] Export เป็น TensorRT/ONNX
- [ ] Batch processing
- [ ] ปิด verbose

### ✅ Training Optimization
- [ ] ใช้ pre-trained weights (Transfer learning)
- [ ] Cache images (`cache=True`)
- [ ] Mixed precision (`amp=True`)
- [ ] เพิ่ม workers (`workers=8`)
- [ ] Early stopping (`patience=20`)
- [ ] ใช้ SSD/NVMe
- [ ] Multi-GPU training

### ✅ Memory Optimization
- [ ] ใช้ `torch.no_grad()` สำหรับ inference
- [ ] ล้าง cache (`torch.cuda.empty_cache()`)
- [ ] ลด batch size
- [ ] ใช้ gradient accumulation
- [ ] Mixed precision training

### ✅ Hardware Optimization
- [ ] ใช้ GPU ที่ดีที่สุด
- [ ] ตั้ง `cudnn.benchmark = True`
- [ ] เพิ่ม RAM ถ้าทำได้
- [ ] ใช้ SSD แทน HDD
- [ ] ปิดโปรแกรมอื่นระหว่าง train

---

<div align="center">

**⚡ "The need for speed is real!" ⚡**

[⬅️ กลับหน้าหลัก](../README.md) | [💡 Tips & Tricks](TIPS_AND_TRICKS.md) | [🐛 Troubleshooting](TROUBLESHOOTING.md)

</div>

---

**Made with ⚡ and 🚀 | 2025**
