# 📕 บทที่ 3: ระดับสูง YOLO12

> เจาะลึกสถาปัตยกรรม และเทคนิคขั้นสูงสำหรับ YOLO12

---

## 📚 สารบัญ

1. [สถาปัตยกรรมภายในเชิงลึก](#1-สถาปัตยกรรมภายในเชิงลึก)
2. [Area Attention Mechanism](#2-area-attention-mechanism)
3. [R-ELAN Architecture](#3-r-elan-architecture)
4. [Custom Architecture](#4-custom-architecture)
5. [Advanced Training Techniques](#5-advanced-training-techniques)
6. [Model Optimization](#6-model-optimization)
7. [Multi-task Learning](#7-multi-task-learning)
8. [Research และ Future Directions](#8-research-และ-future-directions)

---

## 1. สถาปัตยกรรมภายในเชิงลึก

### 🏗️ Overview ของ YOLO12 Architecture

```
Input Image (640x640x3)
        ↓
┌──────────────────────────────────────┐
│         BACKBONE (R-ELAN + A2)       │
│                                       │
│  Stage 1: Conv + Area Attention      │
│    → Feature Map 1 (320x320x64)      │
│                                       │
│  Stage 2: Conv + Area Attention      │
│    → Feature Map 2 (160x160x128)     │
│                                       │
│  Stage 3: Conv + Area Attention      │
│    → Feature Map 3 (80x80x256)       │
│                                       │
│  Stage 4: Conv + Area Attention      │
│    → Feature Map 4 (40x40x512)       │
│                                       │
│  Stage 5: Conv + Area Attention      │
│    → Feature Map 5 (20x20x1024)      │
└──────────────────────────────────────┘
        ↓
┌──────────────────────────────────────┐
│         NECK (PAN-FPN)               │
│                                       │
│  Top-down Pathway:                   │
│    P5 → P4 → P3 (Feature Pyramid)    │
│                                       │
│  Bottom-up Pathway:                  │
│    P3 → P4 → P5 (Path Aggregation)   │
└──────────────────────────────────────┘
        ↓
┌──────────────────────────────────────┐
│         HEAD (Detection)             │
│                                       │
│  Small Objects:  P3 (80x80)          │
│  Medium Objects: P4 (40x40)          │
│  Large Objects:  P5 (20x20)          │
│                                       │
│  Each grid cell predicts:            │
│    - Bounding Box (x, y, w, h)       │
│    - Objectness Score                │
│    - Class Probabilities             │
└──────────────────────────────────────┘
        ↓
Output Predictions
```

### 🔬 เปรียบเทียบกับ YOLOv11

| Component | YOLOv11 | YOLO12 | ปรับปรุง |
|-----------|---------|---------|----------|
| **Backbone** | CSPDarknet | R-ELAN + A2 | ✅ Attention-based |
| **Attention** | SPPF | Area Attention | ✅ เร็วกว่า, แม่นกว่า |
| **Convolution** | Standard 3×3 | 7×7 Separable | ✅ Receptive field ใหญ่ขึ้น |
| **Feature Aggregation** | ELAN | R-ELAN | ✅ Residual connections |
| **Optimization** | Flash Attention ไม่มี | FlashAttention | ✅ เร็วขึ้น 2x |
| **Parameters** | 2.6M | 2.5M | ✅ เบากว่า |
| **Speed (T4)** | 1.65ms | 1.64ms | ✅ เร็วกว่า |
| **mAP** | 39.4% | 40.6% | ✅ แม่นกว่า 1.2% |

### 📊 Mathematical Foundation

#### 1. **Detection Formula**

YOLO12 ทำนายผลลัพธ์ผ่านฟังก์ชัน:

```
P(Class | Box) = P(Object) × P(Class | Object)

โดยที่:
- P(Object) = Objectness score (มีวัตถุหรือไม่)
- P(Class | Object) = Class probability (ประเภทของวัตถุ)
```

#### 2. **Loss Function**

YOLO12 ใช้ Multi-task Loss:

```
L_total = L_box + L_obj + L_cls

L_box  = Box loss (CIoU Loss)
L_obj  = Objectness loss (BCE Loss)
L_cls  = Classification loss (BCE Loss)
```

**CIoU Loss** (Complete IoU):

```
CIoU = 1 - IoU + ρ²(b, b_gt) / c² + αv

โดยที่:
- IoU = Intersection over Union
- ρ = Euclidean distance ระหว่างจุดกึ่งกลาง
- c = diagonal length ของ smallest enclosing box
- v = consistency of aspect ratio
- α = positive trade-off parameter
```

### 🧮 Layer-by-Layer Analysis

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# ดูโครงสร้างแต่ละ layer
print(model.model)

# สรุป:
"""
YOLO12n Architecture:

[0] Conv2d (3 → 16, k=3, s=2, p=1)          # Stem
[1] Conv2d (16 → 32, k=3, s=2, p=1)

[2-5] R-ELAN Block 1 + Area Attention       # Stage 1
[6-9] R-ELAN Block 2 + Area Attention       # Stage 2
[10-13] R-ELAN Block 3 + Area Attention     # Stage 3
[14-17] R-ELAN Block 4 + Area Attention     # Stage 4

[18] SPPF (Spatial Pyramid Pooling Fast)

[19-23] PAN-FPN Neck

[24] Detection Head (Small)
[25] Detection Head (Medium)
[26] Detection Head (Large)
"""
```

---

## 2. Area Attention Mechanism

### 🔍 Area Attention (A2) คืออะไร?

Area Attention เป็นนวัตกรรมหลักของ YOLO12 ที่ทำให้เร็วเท่า CNN แต่แม่นเท่า Transformer!

### 📐 Algorithm

```python
# Pseudo-code สำหรับ Area Attention

def area_attention(x, num_areas=4, direction='horizontal'):
    """
    Area Attention mechanism

    Args:
        x: Input feature map [B, C, H, W]
        num_areas: จำนวนส่วนที่แบ่ง (default=4)
        direction: 'horizontal' หรือ 'vertical'
    """
    B, C, H, W = x.shape

    # 1. แบ่ง feature map เป็น areas
    if direction == 'horizontal':
        # แบ่งตามแนวนอน
        areas = x.split(H // num_areas, dim=2)
    else:
        # แบ่งตามแนวตั้ง
        areas = x.split(W // num_areas, dim=3)

    # 2. คำนวณ Attention สำหรับแต่ละ area
    attended_areas = []
    for area in areas:
        # Self-attention within each area
        q = linear_q(area)  # Query
        k = linear_k(area)  # Key
        v = linear_v(area)  # Value

        # Attention scores with FlashAttention
        attn = flash_attention(q, k, v)
        attended_areas.append(attn)

    # 3. รวม areas กลับเข้าด้วยกัน
    output = torch.cat(attended_areas, dim=2 if direction == 'horizontal' else 3)

    return output
```

### 🎯 ทำไม Area Attention ถึงเร็ว?

**Traditional Self-Attention:**
```
Complexity: O(N²)

สำหรับภาพ 640×640:
N = 640 × 640 = 409,600 pixels
Complexity = 409,600² ≈ 167 billion operations! 😱
```

**Area Attention:**
```
Complexity: O(N²/L)

แบ่งเป็น L=4 areas:
N_per_area = 409,600 / 4 = 102,400
Complexity = 4 × (102,400²) ≈ 42 billion operations
→ เร็วขึ้น 4x! 🚀
```

### 💻 Implementation ใน PyTorch

```python
import torch
import torch.nn as nn
from flash_attn import flash_attn_func

class AreaAttention(nn.Module):
    """Area Attention Module"""

    def __init__(self, dim, num_heads=8, num_areas=4, qkv_bias=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_areas = num_areas
        self.head_dim = dim // num_heads

        # Linear layers สำหรับ Q, K, V
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, C, H, W = x.shape

        # Reshape: [B, C, H, W] → [B, H*W, C]
        x = x.flatten(2).transpose(1, 2)
        N = H * W

        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, num_heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # แบ่งเป็น areas
        area_size = N // self.num_areas
        outputs = []

        for i in range(self.num_areas):
            start = i * area_size
            end = (i + 1) * area_size if i < self.num_areas - 1 else N

            # Area attention with FlashAttention
            q_area = q[:, :, start:end, :]
            k_area = k[:, :, start:end, :]
            v_area = v[:, :, start:end, :]

            attn_out = flash_attn_func(q_area, k_area, v_area)
            outputs.append(attn_out)

        # รวม areas
        x = torch.cat(outputs, dim=2)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)

        # Reshape กลับ: [B, N, C] → [B, C, H, W]
        x = x.transpose(1, 2).reshape(B, C, H, W)

        return x
```

### 📊 Visualization

```python
import matplotlib.pyplot as plt
import torch

def visualize_area_attention(feature_map, num_areas=4):
    """แสดง attention map ของแต่ละ area"""

    fig, axes = plt.subplots(1, num_areas + 1, figsize=(15, 3))

    # แสดง feature map เดิม
    axes[0].imshow(feature_map.mean(0).cpu(), cmap='viridis')
    axes[0].set_title('Original')
    axes[0].axis('off')

    # แบ่งและแสดงแต่ละ area
    H = feature_map.shape[1]
    area_size = H // num_areas

    for i in range(num_areas):
        start = i * area_size
        end = (i + 1) * area_size

        area = feature_map[:, start:end, :]
        axes[i + 1].imshow(area.mean(0).cpu(), cmap='hot')
        axes[i + 1].set_title(f'Area {i+1}')
        axes[i + 1].axis('off')

    plt.tight_layout()
    plt.savefig('area_attention_viz.png')

# ใช้งาน
model = YOLO('yolo12n.pt')
img = torch.randn(1, 3, 640, 640)

# ดึง intermediate features
features = model.model(img, visualize=True)
visualize_area_attention(features[10])  # layer 10
```

---

## 3. R-ELAN Architecture

### 🏗️ R-ELAN คืออะไร?

**R-ELAN** = **Residual Efficient Layer Aggregation Networks**

ปรับปรุงจาก ELAN โดยเพิ่ม Residual Connections เพื่อแก้ปัญหา:
- ✅ Gradient vanishing
- ✅ การ optimize ที่ยาก
- ✅ การรวม features ที่ไม่มีประสิทธิภาพ

### 📊 ELAN vs R-ELAN

```
ELAN (YOLOv7-v11):
Input → Conv1 ─┬→ Conv2 → Conv3 ─┬→ Concat → Output
                │                  │
                └─────────────────→┘

R-ELAN (YOLO12):
Input → Conv1 ─┬→ Conv2 → Conv3 ─┬→ Concat → Output
       ↓        │         ↓        │           ↑
       └────────┼─────────┼────────┘           │
                └─────────┴────────────────────┘
         (Residual Connections)
```

### 💻 Implementation

```python
import torch
import torch.nn as nn

class RELAN(nn.Module):
    """Residual Efficient Layer Aggregation Networks"""

    def __init__(self, in_channels, out_channels, num_blocks=4):
        super().__init__()

        mid_channels = out_channels // 2

        # Stem convolution
        self.stem = nn.Conv2d(in_channels, mid_channels, 1, 1, 0)

        # Multiple conv blocks
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
                nn.BatchNorm2d(mid_channels),
                nn.SiLU(inplace=True)
            )
            for _ in range(num_blocks)
        ])

        # Aggregation convolution
        total_channels = mid_channels * (num_blocks + 1)
        self.aggregate = nn.Conv2d(total_channels, out_channels, 1, 1, 0)

        # Residual connection (shortcut)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        # Save input for residual
        identity = self.shortcut(x)

        # Stem
        out = self.stem(x)
        features = [out]

        # Multiple blocks with intermediate concatenations
        for block in self.blocks:
            out = block(out)
            features.append(out)

        # Concatenate all features
        out = torch.cat(features, dim=1)
        out = self.aggregate(out)

        # Add residual
        out = out + identity

        return out
```

### 🎯 ข้อดีของ R-ELAN

1. **Better Gradient Flow**
   ```python
   # ไม่มี Residual: gradient ต้องผ่านหลาย layer
   grad = dL/dx → Layer N → Layer N-1 → ... → Layer 1
   # gradient อาจหายไป (vanishing)

   # มี Residual: gradient มีทางลัด
   grad = dL/dx → Shortcut (direct) + Through layers
   # gradient ไหลได้ดีกว่า
   ```

2. **Richer Feature Representation**
   ```python
   # Concatenate features จากหลาย scale
   features = [stem, block1, block2, block3, block4]
   output = aggregate(concat(features)) + residual
   # ได้ข้อมูลครบทั้งหยาบและละเอียด
   ```

3. **Easier to Optimize**
   ```python
   # Model ลึกขึ้น แต่ train ได้ง่ายขึ้น
   # เพราะมี residual connections
   ```

### 📈 Performance Comparison

```python
# ทดลองเปรียบเทียบ ELAN vs R-ELAN

import torch
import torch.nn as nn
import time

class ELAN(nn.Module):
    """Original ELAN (without residual)"""
    # ... (ไม่มี shortcut)

class RELAN(nn.Module):
    """R-ELAN (with residual)"""
    # ... (มี shortcut)

# สร้าง models
elan = ELAN(64, 128, num_blocks=4)
relan = RELAN(64, 128, num_blocks=4)

# ทดสอบ
x = torch.randn(1, 64, 80, 80)

# Speed test
for model, name in [(elan, 'ELAN'), (relan, 'R-ELAN')]:
    start = time.time()
    for _ in range(100):
        _ = model(x)
    elapsed = time.time() - start
    print(f"{name}: {elapsed:.3f}s")

# Gradient test
x.requires_grad = True
loss_elan = elan(x).sum()
loss_relan = relan(x).sum()

loss_elan.backward()
grad_elan = x.grad.abs().mean()

x.grad = None
loss_relan.backward()
grad_relan = x.grad.abs().mean()

print(f"ELAN gradient: {grad_elan:.6f}")
print(f"R-ELAN gradient: {grad_relan:.6f}")
# R-ELAN จะมี gradient ไหลได้ดีกว่า
```

---

## 4. Custom Architecture

### 🔧 สร้าง Custom Backbone

```python
import torch.nn as nn
from ultralytics.nn.modules import Conv, RELAN, AreaAttention

class CustomBackbone(nn.Module):
    """Custom Backbone สำหรับงานเฉพาะทาง"""

    def __init__(self, in_channels=3):
        super().__init__()

        # Stage 1
        self.stage1 = nn.Sequential(
            Conv(in_channels, 32, 3, 2),  # /2
            Conv(32, 64, 3, 2),            # /4
            RELAN(64, 64, num_blocks=2),
        )

        # Stage 2
        self.stage2 = nn.Sequential(
            Conv(64, 128, 3, 2),           # /8
            RELAN(128, 128, num_blocks=4),
            AreaAttention(128),
        )

        # Stage 3
        self.stage3 = nn.Sequential(
            Conv(128, 256, 3, 2),          # /16
            RELAN(256, 256, num_blocks=4),
            AreaAttention(256),
        )

        # Stage 4
        self.stage4 = nn.Sequential(
            Conv(256, 512, 3, 2),          # /32
            RELAN(512, 512, num_blocks=2),
            AreaAttention(512),
        )

    def forward(self, x):
        features = []

        x = self.stage1(x)
        x = self.stage2(x)
        features.append(x)  # P3: /8

        x = self.stage3(x)
        features.append(x)  # P4: /16

        x = self.stage4(x)
        features.append(x)  # P5: /32

        return features
```

### 🎨 Custom Detection Head

```python
class CustomDetectionHead(nn.Module):
    """Custom Detection Head พร้อม additional outputs"""

    def __init__(self, num_classes=80, with_angle=False):
        super().__init__()
        self.num_classes = num_classes
        self.with_angle = with_angle

        # Standard detection
        self.box_predictor = nn.Conv2d(256, 4, 1)      # x, y, w, h
        self.obj_predictor = nn.Conv2d(256, 1, 1)      # objectness
        self.cls_predictor = nn.Conv2d(256, num_classes, 1)  # classes

        # Additional: Rotation angle (สำหรับ OBB)
        if with_angle:
            self.angle_predictor = nn.Conv2d(256, 1, 1)

    def forward(self, x):
        boxes = self.box_predictor(x)
        objectness = self.obj_predictor(x)
        classes = self.cls_predictor(x)

        outputs = {
            'boxes': boxes,
            'objectness': objectness,
            'classes': classes
        }

        if self.with_angle:
            angles = self.angle_predictor(x)
            outputs['angles'] = angles

        return outputs
```

### 🔬 Replace Backbone ใน YOLO12

```python
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

# วิธีที่ 1: แก้ไข YAML config
custom_config = """
# Custom YOLO12 config

backbone:
  - [-1, 1, CustomBackbone, [3]]  # Custom backbone

head:
  - [-1, 1, CustomDetectionHead, [80, True]]  # Custom head with angle

nc: 80  # number of classes
"""

# Save config
with open('yolo12_custom.yaml', 'w') as f:
    f.write(custom_config)

# โหลด custom model
model = YOLO('yolo12_custom.yaml')
model.load('yolo12n.pt')  # โหลด pretrained weights ส่วนที่ใช้ได้

# Train
model.train(data='data.yaml', epochs=100)
```

### 🎯 Custom Loss Function

```python
import torch
import torch.nn as nn

class CustomYOLOLoss(nn.Module):
    """Custom Loss สำหรับ YOLO12"""

    def __init__(self, num_classes=80):
        super().__init__()
        self.num_classes = num_classes
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: dict with 'boxes', 'objectness', 'classes'
            targets: ground truth boxes and labels
        """

        # 1. Box Loss (CIoU)
        pred_boxes = predictions['boxes']
        target_boxes = targets['boxes']
        box_loss = self.ciou_loss(pred_boxes, target_boxes)

        # 2. Objectness Loss
        pred_obj = predictions['objectness']
        target_obj = targets['objectness']
        obj_loss = self.bce(pred_obj, target_obj)

        # 3. Classification Loss
        pred_cls = predictions['classes']
        target_cls = targets['classes']
        cls_loss = self.bce(pred_cls, target_cls)

        # 4. Custom: Focal Loss (เน้นที่ hard examples)
        focal_weight = (1 - pred_obj.sigmoid()) ** 2
        obj_loss = (focal_weight * obj_loss).mean()

        # Total loss
        total_loss = box_loss + obj_loss + cls_loss

        return {
            'loss': total_loss,
            'box_loss': box_loss,
            'obj_loss': obj_loss,
            'cls_loss': cls_loss
        }

    def ciou_loss(self, pred, target):
        """Complete IoU Loss"""
        # Implementation...
        pass
```

---

## 5. Advanced Training Techniques

### 🎓 Knowledge Distillation

ใช้โมเดลใหญ่ (Teacher) สอนโมเดลเล็ก (Student)

```python
from ultralytics import YOLO
import torch
import torch.nn as nn
import torch.nn.functional as F

class KnowledgeDistillation:
    """Knowledge Distillation สำหรับ YOLO"""

    def __init__(self, teacher_model, student_model, alpha=0.5, temperature=3.0):
        self.teacher = YOLO(teacher_model)
        self.student = YOLO(student_model)
        self.alpha = alpha  # น้ำหนักของ distillation loss
        self.temperature = temperature

        # Freeze teacher
        for param in self.teacher.model.parameters():
            param.requires_grad = False

    def distillation_loss(self, student_logits, teacher_logits, targets):
        """
        Distillation Loss = α * KD_loss + (1-α) * Task_loss
        """
        # 1. Task loss (normal YOLO loss)
        task_loss = self.student.loss(student_logits, targets)

        # 2. Knowledge Distillation loss
        T = self.temperature

        # Soft targets จาก teacher
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)
        student_log_soft = F.log_softmax(student_logits / T, dim=-1)

        # KL Divergence
        kd_loss = F.kl_div(student_log_soft, teacher_soft, reduction='batchmean') * (T ** 2)

        # รวม losses
        total_loss = self.alpha * kd_loss + (1 - self.alpha) * task_loss

        return total_loss

    def train(self, data_yaml, epochs=100):
        """Train student model with distillation"""

        # Custom training loop
        # ... (implementation)

        pass

# ใช้งาน
kd = KnowledgeDistillation(
    teacher_model='yolo12x.pt',  # โมเดลใหญ่
    student_model='yolo12n.pt',  # โมเดลเล็ก
    alpha=0.5,
    temperature=3.0
)

kd.train('data.yaml', epochs=100)
```

### 🔄 Self-Training / Pseudo-Labeling

ใช้โมเดลสร้าง labels สำหรับข้อมูลที่ไม่มี labels

```python
from ultralytics import YOLO
from pathlib import Path

class SelfTraining:
    """Self-Training สำหรับ Semi-Supervised Learning"""

    def __init__(self, model_path, conf_threshold=0.8):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def generate_pseudo_labels(self, unlabeled_images, output_dir):
        """สร้าง pseudo-labels จากข้อมูลที่ไม่มี label"""

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        results = self.model(unlabeled_images, conf=self.conf_threshold)

        pseudo_count = 0
        for r, img_path in zip(results, unlabeled_images):
            if len(r.boxes) > 0:
                # บันทึก pseudo-label
                label_path = output_dir / f"{Path(img_path).stem}.txt"
                r.save_txt(str(label_path))
                pseudo_count += 1

        print(f"Generated {pseudo_count} pseudo-labels")
        return pseudo_count

    def iterative_training(self, labeled_data, unlabeled_images, iterations=5):
        """Self-training แบบ iterative"""

        for i in range(iterations):
            print(f"\n=== Iteration {i+1}/{iterations} ===")

            # 1. Train บน labeled data
            self.model.train(data=labeled_data, epochs=50)

            # 2. Generate pseudo-labels
            pseudo_dir = f'pseudo_labels_iter{i+1}/'
            self.generate_pseudo_labels(unlabeled_images, pseudo_dir)

            # 3. รวม labeled + pseudo-labeled data
            # (update data.yaml)

            # 4. เพิ่ม confidence threshold (เข้มงวดขึ้น)
            self.conf_threshold += 0.05

# ใช้งาน
self_trainer = SelfTraining('yolo12m.pt', conf_threshold=0.8)

self_trainer.iterative_training(
    labeled_data='labeled.yaml',
    unlabeled_images='unlabeled_images/',
    iterations=5
)
```

### 🎯 Active Learning

เลือกภาพที่โมเดลไม่แน่ใจมา label เพิ่ม

```python
import numpy as np

class ActiveLearning:
    """Active Learning สำหรับเลือกภาพที่ควร label"""

    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def uncertainty_sampling(self, images, k=100):
        """เลือก k ภาพที่โมเดลไม่แน่ใจที่สุด"""

        results = self.model(images, verbose=False)

        uncertainties = []
        for r in results:
            if len(r.boxes) > 0:
                # ความไม่แน่ใจ = 1 - max(confidence)
                max_conf = r.boxes.conf.max().item()
                uncertainty = 1 - max_conf
            else:
                # ไม่เจอวัตถุเลย = ไม่แน่ใจมาก
                uncertainty = 1.0

            uncertainties.append(uncertainty)

        # เรียงตาม uncertainty (สูง → ต่ำ)
        indices = np.argsort(uncertainties)[::-1]

        # เลือก top-k
        selected_indices = indices[:k]
        selected_images = [images[i] for i in selected_indices]

        return selected_images

    def diversity_sampling(self, images, k=100):
        """เลือกภาพที่หลากหลาย (ไม่ซ้ำกัน)"""

        results = self.model(images, verbose=False)

        # Extract features
        features = []
        for r in results:
            # ใช้ feature จาก backbone
            feat = r.features[-1].mean(dim=[2, 3])  # Global average pooling
            features.append(feat.cpu().numpy())

        features = np.array(features)

        # K-means clustering
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=k)
        kmeans.fit(features)

        # เลือกภาพที่ใกล้ center แต่ละ cluster
        selected_indices = []
        for i in range(k):
            cluster_indices = np.where(kmeans.labels_ == i)[0]
            center = kmeans.cluster_centers_[i]

            # หาภาพที่ใกล้ center ที่สุด
            distances = np.linalg.norm(features[cluster_indices] - center, axis=1)
            closest_idx = cluster_indices[np.argmin(distances)]
            selected_indices.append(closest_idx)

        selected_images = [images[i] for i in selected_indices]

        return selected_images

# ใช้งาน
active_learner = ActiveLearning('yolo12m.pt')

# เลือกภาพที่ไม่แน่ใจ
uncertain_images = active_learner.uncertainty_sampling(
    unlabeled_images,
    k=100
)

# หรือเลือกภาพที่หลากหลาย
diverse_images = active_learner.diversity_sampling(
    unlabeled_images,
    k=100
)

print(f"Selected {len(uncertain_images)} images for labeling")
```

---

## 6. Model Optimization

### ⚡ Quantization (ลดขนาดและเพิ่มความเร็ว)

```python
from ultralytics import YOLO
import torch

model = YOLO('yolo12n.pt')

# 1. Post-Training Quantization (PTQ)
# แปลง FP32 → INT8
model_int8 = torch.quantization.quantize_dynamic(
    model.model,
    {torch.nn.Conv2d, torch.nn.Linear},
    dtype=torch.qint8
)

# ทดสอบ
results = model(img)  # FP32
results_int8 = model_int8(img)  # INT8

# เปรียบเทียบ
print(f"FP32 size: {model.model_size:.1f} MB")
print(f"INT8 size: {model_int8.model_size:.1f} MB")  # เล็กกว่า ~4x
```

### 🔧 Pruning (ตัดส่วนที่ไม่สำคัญทิ้ง)

```python
import torch.nn.utils.prune as prune

def prune_model(model, amount=0.3):
    """
    Prune (ตัด) neurons ที่มีค่าน้อย

    Args:
        model: YOLO model
        amount: สัดส่วนที่ต้องการตัด (0.3 = 30%)
    """

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            # L1 unstructured pruning
            prune.l1_unstructured(module, name='weight', amount=amount)

            # ทำให้ถาวร
            prune.remove(module, 'weight')

    return model

# ใช้งาน
model = YOLO('yolo12n.pt')
model_pruned = prune_model(model.model, amount=0.3)

# Fine-tune หลัง prune
model.train(data='data.yaml', epochs=20)
```

### 🚀 TensorRT Optimization (NVIDIA GPU)

```python
from ultralytics import YOLO

model = YOLO('yolo12n.pt')

# Export to TensorRT
model.export(
    format='engine',
    half=True,  # FP16
    workspace=4,  # GB
    batch=1,
    imgsz=640
)

# โหลด TensorRT model
model_trt = YOLO('yolo12n.engine')

# ทดสอบความเร็ว
import time

img = 'test.jpg'

# PyTorch
start = time.time()
for _ in range(100):
    _ = model(img)
pytorch_time = time.time() - start

# TensorRT
start = time.time()
for _ in range(100):
    _ = model_trt(img)
tensorrt_time = time.time() - start

print(f"PyTorch: {pytorch_time:.3f}s")
print(f"TensorRT: {tensorrt_time:.3f}s")
print(f"Speedup: {pytorch_time/tensorrt_time:.2f}x")
# TensorRT เร็วกว่า 2-3x!
```

---

## 7. Multi-task Learning

### 🎯 Multi-task Model (Detection + Segmentation + Pose)

```python
from ultralytics import YOLO

class MultiTaskYOLO:
    """YOLO12 Multi-task Learning"""

    def __init__(self):
        self.det_model = YOLO('yolo12n.pt')          # Detection
        self.seg_model = YOLO('yolo12n-seg.pt')      # Segmentation
        self.pose_model = YOLO('yolo12n-pose.pt')    # Pose

    def predict(self, img):
        """ทำทุก task พร้อมกัน"""

        results = {
            'detection': self.det_model(img),
            'segmentation': self.seg_model(img),
            'pose': self.pose_model(img)
        }

        return results

    def train_multitask(self, data_yaml, epochs=100):
        """Train ทั้ง 3 tasks พร้อมกัน"""

        # ใช้ shared backbone (ประหยัดหน่วยความจำ)
        # ... (implementation)

        pass

# ใช้งาน
multi_model = MultiTaskYOLO()
results = multi_model.predict('image.jpg')

# แสดงผลทั้งหมด
results['detection'][0].show()
results['segmentation'][0].show()
results['pose'][0].show()
```

---

## 8. Research และ Future Directions

### 🔬 เทคนิคใหม่ๆ ในปี 2025

1. **Vision-Language Models**
   - ผสม YOLO12 กับ Language Models
   - ตรวจจับวัตถุจากคำอธิบาย (text prompts)

2. **Zero-Shot Detection**
   - ตรวจจับวัตถุที่ไม่เคยเห็นมาก่อน
   - ใช้ knowledge จาก pretrained models

3. **Efficient Attention**
   - พัฒนา Area Attention ให้เร็วขึ้นอีก
   - Linear Attention, Sparse Attention

4. **Neural Architecture Search (NAS)**
   - หา architecture ที่ดีที่สุดอัตโนมัติ

### 📊 Benchmarks และ Competitions

- **COCO Dataset**: mAP50-95
- **Objects365**: Large-scale detection
- **Roboflow 100**: 100 diverse datasets

### 🎓 การวิจัยต่อ

**แนวทางที่น่าสนใจ:**
1. ปรับปรุง Area Attention
2. Efficient training methods
3. Domain adaptation
4. Few-shot learning
5. Continual learning

---

## 📚 สรุป

ในบทนี้คุณได้เรียนรู้:

- ✅ สถาปัตยกรรมภายในของ YOLO12 เชิงลึก
- ✅ Area Attention และ R-ELAN
- ✅ Custom Architecture
- ✅ Advanced Training Techniques
- ✅ Model Optimization
- ✅ Multi-task Learning
- ✅ Research Directions

---

<div align="center">

**🎉 ยินดีด้วย! คุณผ่านคอร์ส YOLO12 ทั้งหมดแล้ว!**

[⬅️ บทที่ 2](02-intermediate.md) | [🏠 หน้าหลัก](../README.md) | [🎓 Workshops](../workshops/)

---

**ขั้นต่อไป:** ลองทำ Workshops และสร้างโปรเจกต์ของคุณเอง!

</div>
