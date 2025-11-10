# 🐍 Workshop 6: เกมงูควบคุมด้วยท่าทาง (Gesture Snake Game)

> **"งูที่ไม่ต้องกดปุ่ม แค่โบกมือก็เลี้ยว!"** 🐍✋

---

## 🎯 วัตถุประสงค์

สร้างเกมงูคลาสสิก แต่ควบคุมด้วยการโบกมือ!
- ✅ โบกมือซ้าย = เลี้ยวซ้าย
- ✅ โบกมือขวา = เลี้ยวขวา
- ✅ ยกมือขึ้น = เลี้ยวขึ้น
- ✅ มือลง = เลี้ยวลง
- ✅ Real-time Hand Detection
- ✅ สนุกมาก! 🎉

**Level:** ⭐⭐⭐ Advanced
**เวลา:** 1-2 ชั่วโมง
**สนุก:** 10/10! 🌟🌟🌟🌟🌟

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python pygame numpy
```

---

## 🚀 โค้ดเกม

### Part 1: Hand Gesture Detector

```python
"""
hand_gesture_detector.py
ตรวจจับท่าทางมือด้วย YOLO12 Pose
"""

from ultralytics import YOLO
import cv2
import numpy as np

class HandGestureDetector:
    """ตรวจจับท่าทางมือ"""

    def __init__(self, model_path='yolo12n-pose.pt'):
        self.model = YOLO(model_path)

        # Keypoint indices for hands
        self.LEFT_WRIST = 9
        self.RIGHT_WRIST = 10
        self.NOSE = 0

        # State
        self.last_gesture = 'NEUTRAL'
        self.gesture_threshold = 50  # pixels

        print("✅ Hand Gesture Detector initialized")

    def detect(self, frame):
        """ตรวจจับท่าทาง"""
        results = self.model(frame, verbose=False)

        gesture = 'NEUTRAL'
        keypoints = None
        hand_pos = None

        if len(results) > 0 and results[0].keypoints is not None:
            kpts = results[0].keypoints.data[0]

            if len(kpts) > 0:
                keypoints = kpts.cpu().numpy()

                # ดึงตำแหน่ง
                nose = keypoints[self.NOSE][:2]
                left_wrist = keypoints[self.LEFT_WRIST][:2]
                right_wrist = keypoints[self.RIGHT_WRIST][:2]

                # ใช้มือขวาเป็นหลัก
                hand_pos = right_wrist

                # กำหนดจุดกึ่งกลาง
                center_x = frame.shape[1] / 2
                center_y = frame.shape[0] / 2

                # ตรวจจับทิศทาง
                dx = hand_pos[0] - center_x
                dy = hand_pos[1] - center_y

                # ทิศทางที่ชัดเจนที่สุด
                if abs(dx) > abs(dy):
                    # แนวนอน
                    if dx > self.gesture_threshold:
                        gesture = 'RIGHT'
                    elif dx < -self.gesture_threshold:
                        gesture = 'LEFT'
                else:
                    # แนวตั้ง
                    if dy > self.gesture_threshold:
                        gesture = 'DOWN'
                    elif dy < -self.gesture_threshold:
                        gesture = 'UP'

                self.last_gesture = gesture

        return gesture, keypoints, hand_pos

    def visualize(self, frame, gesture, keypoints, hand_pos):
        """แสดงผลลัพธ์"""
        vis = frame.copy()

        # วาดกริด
        h, w = frame.shape[:2]
        cv2.line(vis, (w//2, 0), (w//2, h), (100, 100, 100), 1)
        cv2.line(vis, (0, h//2), (w, h//2), (100, 100, 100), 1)

        # วาด keypoints
        if keypoints is not None:
            for kpt in keypoints:
                x, y = int(kpt[0]), int(kpt[1])
                if x > 0 and y > 0:
                    cv2.circle(vis, (x, y), 3, (0, 255, 0), -1)

        # วาดมือ
        if hand_pos is not None:
            x, y = int(hand_pos[0]), int(hand_pos[1])
            cv2.circle(vis, (x, y), 15, (0, 0, 255), 3)

        # แสดงท่าทาง
        gesture_colors = {
            'UP': (0, 255, 0),
            'DOWN': (0, 255, 255),
            'LEFT': (255, 0, 0),
            'RIGHT': (255, 255, 0),
            'NEUTRAL': (128, 128, 128)
        }
        color = gesture_colors.get(gesture, (255, 255, 255))

        # แสดงลูกศร
        arrow_map = {
            'UP': '↑',
            'DOWN': '↓',
            'LEFT': '←',
            'RIGHT': '→',
            'NEUTRAL': '•'
        }
        arrow = arrow_map.get(gesture, '•')

        cv2.putText(vis, f"{arrow} {gesture}", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

        return vis
```

---

### Part 2: Snake Game

```python
"""
snake_game_gesture.py
เกมงูควบคุมด้วยท่าทาง!
"""

import pygame
import cv2
import numpy as np
from hand_gesture_detector import HandGestureDetector
import random
from collections import deque

# Initialize Pygame
pygame.init()

# Constants
SCREEN_WIDTH = 600
SCREEN_HEIGHT = 600
GRID_SIZE = 20
GRID_WIDTH = SCREEN_WIDTH // GRID_SIZE
GRID_HEIGHT = SCREEN_HEIGHT // GRID_SIZE

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
DARK_GREEN = (0, 180, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)
YELLOW = (255, 255, 0)

# Directions
UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)

class Snake:
    """งู"""

    def __init__(self):
        # เริ่มกลางจอ
        start_x = GRID_WIDTH // 2
        start_y = GRID_HEIGHT // 2

        self.body = deque([
            (start_x, start_y),
            (start_x - 1, start_y),
            (start_x - 2, start_y)
        ])
        self.direction = RIGHT
        self.grow = False

    def move(self):
        """เคลื่อนที่"""
        head = self.body[0]
        new_head = (
            head[0] + self.direction[0],
            head[1] + self.direction[1]
        )

        self.body.appendleft(new_head)

        if not self.grow:
            self.body.pop()
        else:
            self.grow = False

    def change_direction(self, new_direction):
        """เปลี่ยนทิศทาง"""
        # ป้องกันการถอยหลัง
        if (new_direction[0] * -1, new_direction[1] * -1) != self.direction:
            self.direction = new_direction

    def eat(self):
        """กินอาหาร"""
        self.grow = True

    def check_collision(self):
        """ชนตัวเองหรือกำแพง?"""
        head = self.body[0]

        # ชนกำแพง
        if (head[0] < 0 or head[0] >= GRID_WIDTH or
            head[1] < 0 or head[1] >= GRID_HEIGHT):
            return True

        # ชนตัวเอง
        if head in list(self.body)[1:]:
            return True

        return False

    def draw(self, screen):
        """วาดงู"""
        for i, segment in enumerate(self.body):
            x = segment[0] * GRID_SIZE
            y = segment[1] * GRID_SIZE

            # หัวงูเป็นสีเขียวสด
            if i == 0:
                color = GREEN
                pygame.draw.rect(screen, color, (x, y, GRID_SIZE, GRID_SIZE))
                # วาดตา
                eye_size = 3
                pygame.draw.circle(screen, BLACK,
                                 (x + 5, y + 5), eye_size)
                pygame.draw.circle(screen, BLACK,
                                 (x + 15, y + 5), eye_size)
            else:
                # ตัวงูค่อยๆ เข้มขึ้น
                color = DARK_GREEN
                pygame.draw.rect(screen, color, (x, y, GRID_SIZE-1, GRID_SIZE-1))


class Food:
    """อาหาร"""

    def __init__(self, snake_body):
        self.position = self.generate_position(snake_body)
        self.color = RED

    def generate_position(self, snake_body):
        """สุ่มตำแหน่งที่ไม่ทับงู"""
        while True:
            pos = (
                random.randint(0, GRID_WIDTH - 1),
                random.randint(0, GRID_HEIGHT - 1)
            )
            if pos not in snake_body:
                return pos

    def draw(self, screen):
        """วาดอาหาร"""
        x = self.position[0] * GRID_SIZE
        y = self.position[1] * GRID_SIZE

        # วาดเป็นวงกลม (แอปเปิล)
        center = (x + GRID_SIZE // 2, y + GRID_SIZE // 2)
        pygame.draw.circle(screen, self.color, center, GRID_SIZE // 2)

        # ก้าน
        pygame.draw.line(screen, DARK_GREEN,
                        (center[0], y),
                        (center[0], y + 5), 2)


class SnakeGame:
    """เกมงู"""

    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Snake Game - Gesture Control")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.big_font = pygame.font.Font(None, 72)

        self.gesture_detector = HandGestureDetector()
        self.cap = cv2.VideoCapture(0)

        # Gesture mapping
        self.gesture_map = {
            'UP': UP,
            'DOWN': DOWN,
            'LEFT': LEFT,
            'RIGHT': RIGHT
        }

        self.reset()

        print("🎮 Game initialized!")
        print("📸 Controls:")
        print("   - Move your RIGHT hand to control snake")
        print("   - Hand UP/DOWN/LEFT/RIGHT = Snake direction")
        print("   - Press SPACE to start/restart")
        print("   - Press Q to quit")

    def reset(self):
        """รีเซ็ตเกม"""
        self.snake = Snake()
        self.food = Food(self.snake.body)
        self.score = 0
        self.game_over = False
        self.started = False
        self.speed = 10  # FPS

    def run(self):
        """รันเกม"""
        running = True
        last_gesture = 'NEUTRAL'

        while running:
            # อ่าน gesture
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)

                gesture, keypoints, hand_pos = self.gesture_detector.detect(frame)

                # แสดงผล webcam
                vis_frame = self.gesture_detector.visualize(
                    frame, gesture, keypoints, hand_pos
                )
                cv2.imshow('Gesture Control', vis_frame)

                # ควบคุมงู (เปลี่ยนทิศทางเมื่อ gesture เปลี่ยน)
                if self.started and not self.game_over:
                    if gesture != last_gesture and gesture in self.gesture_map:
                        self.snake.change_direction(self.gesture_map[gesture])
                        last_gesture = gesture

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        if not self.started:
                            self.started = True
                        elif self.game_over:
                            self.reset()
                            self.started = True

                    if event.key == pygame.K_q:
                        running = False

                    # Keyboard backup control
                    if self.started and not self.game_over:
                        if event.key == pygame.K_UP:
                            self.snake.change_direction(UP)
                        elif event.key == pygame.K_DOWN:
                            self.snake.change_direction(DOWN)
                        elif event.key == pygame.K_LEFT:
                            self.snake.change_direction(LEFT)
                        elif event.key == pygame.K_RIGHT:
                            self.snake.change_direction(RIGHT)

            # Update
            if self.started and not self.game_over:
                self.update()

            # Draw
            self.draw()

            # FPS
            self.clock.tick(self.speed)

            # ตรวจสอบ key press จาก OpenCV
            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        pygame.quit()

    def update(self):
        """อัพเดทเกม"""
        # เคลื่อนที่
        self.snake.move()

        # ตรวจสอบชน
        if self.snake.check_collision():
            self.game_over = True
            return

        # ตรวจสอบกินอาหาร
        head = self.snake.body[0]
        if head == self.food.position:
            self.snake.eat()
            self.score += 10
            self.food = Food(self.snake.body)

            # เร็วขึ้นเรื่อยๆ
            self.speed = min(20, 10 + self.score // 50)

    def draw(self):
        """วาดเกม"""
        # พื้นหลัง
        self.screen.fill(BLACK)

        # วาดกริด
        for x in range(0, SCREEN_WIDTH, GRID_SIZE):
            pygame.draw.line(self.screen, (30, 30, 30),
                           (x, 0), (x, SCREEN_HEIGHT))
        for y in range(0, SCREEN_HEIGHT, GRID_SIZE):
            pygame.draw.line(self.screen, (30, 30, 30),
                           (0, y), (SCREEN_WIDTH, y))

        if not self.started:
            # หน้าจอเริ่มต้น
            title = self.big_font.render("SNAKE", True, GREEN)
            subtitle = self.font.render("Press SPACE to start", True, WHITE)
            gesture_text = self.font.render("Move your hand to control!", True, YELLOW)

            self.screen.blit(title, (
                SCREEN_WIDTH // 2 - title.get_width() // 2,
                SCREEN_HEIGHT // 2 - 100
            ))
            self.screen.blit(subtitle, (
                SCREEN_WIDTH // 2 - subtitle.get_width() // 2,
                SCREEN_HEIGHT // 2
            ))
            self.screen.blit(gesture_text, (
                SCREEN_WIDTH // 2 - gesture_text.get_width() // 2,
                SCREEN_HEIGHT // 2 + 50
            ))

        else:
            # วาดงูและอาหาร
            self.snake.draw(self.screen)
            self.food.draw(self.screen)

            # แสดงคะแนน
            score_text = self.font.render(f"Score: {self.score}", True, WHITE)
            self.screen.blit(score_text, (10, 10))

            # แสดงความเร็ว
            speed_text = self.font.render(f"Speed: {self.speed}", True, YELLOW)
            self.screen.blit(speed_text, (10, 50))

            # Game over
            if self.game_over:
                # Overlay
                overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
                overlay.set_alpha(180)
                overlay.fill(BLACK)
                self.screen.blit(overlay, (0, 0))

                game_over_text = self.big_font.render("GAME OVER", True, RED)
                score_text = self.font.render(f"Score: {self.score}", True, WHITE)
                restart_text = self.font.render("Press SPACE to restart", True, WHITE)

                self.screen.blit(game_over_text, (
                    SCREEN_WIDTH // 2 - game_over_text.get_width() // 2,
                    SCREEN_HEIGHT // 2 - 100
                ))
                self.screen.blit(score_text, (
                    SCREEN_WIDTH // 2 - score_text.get_width() // 2,
                    SCREEN_HEIGHT // 2
                ))
                self.screen.blit(restart_text, (
                    SCREEN_WIDTH // 2 - restart_text.get_width() // 2,
                    SCREEN_HEIGHT // 2 + 50
                ))

        pygame.display.flip()


def main():
    print("🐍 Snake Game - Gesture Control")
    print("="*50)

    game = SnakeGame()
    game.run()

    print("\n👋 Thanks for playing!")


if __name__ == "__main__":
    main()
```

---

## 🎮 วิธีเล่น

### 1. รันเกม

```bash
python snake_game_gesture.py
```

### 2. การควบคุม

**ท่าทาง (แนะนำ):**
- ✋ **มือขวาขึ้น** = งูไปบน
- ✋ **มือขวาลง** = งูไปล่าง
- ✋ **มือขวาซ้าย** = งูเลี้ยวซ้าย
- ✋ **มือขวาขวา** = งูเลี้ยวขวา

**คีย์บอร์ด (สำรอง):**
- `Arrow Keys` - ควบคุมงู
- `SPACE` - เริ่ม/รีสตาร์ท
- `Q` - ออก

### 3. กติกา

- 🐍 กินอาหารสีแดง = ได้ 10 คะแนน + ยาวขึ้น
- ⚡ ยิ่งคะแนนสูง ยิ่งเร็ว!
- ❌ ชนตัวเอง หรือ ชนกำแพง = Game Over!
- 🏆 พยายามทำคะแนนให้สูงที่สุด!

---

## 🎯 Features

✅ **Gesture Control** - ควบคุมด้วยมือ (ไม่ต้องแตะคีย์บอร์ด!)
✅ **Classic Snake** - เกมงูคลาสสิกที่ทุกคนรู้จัก
✅ **Progressive Difficulty** - ยิ่งเก่งยิ่งเร็ว
✅ **Score System** - นับคะแนน
✅ **Visual Feedback** - เห็นมือและทิศทางชัดเจน
✅ **Keyboard Backup** - มี keyboard สำรอง

---

## 💡 เคล็ดลับการเล่น

1. **ตำแหน่ง** - นั่งห่างกล้อง ~1-2 เมตร
2. **มือชัดเจน** - โบกมือให้ชัดเจน อย่าลังเล
3. **ทิศทางล่วงหน้า** - คิดทิศทางล่วงหน้า 1-2 ก้าว
4. **สงบ** - อย่าตื่นเกินไป ค่อยๆ เล่น
5. **ฝึก** - ยิ่งเล่นยิ่งเก่ง! 💪

**มุกตลก:**
> "เล่นเกมงูด้วยมือ = ออกกำลังกาย + เล่นเกม
> ได้ทั้งสนุกและฟิต! 🏋️‍♂️🎮"

---

## 🔧 ปรับแต่ง

### ความยาก

```python
# ใน snake_game_gesture.py

# ง่ายขึ้น
self.speed = 8              # ช้าลง (จาก 10)
self.gesture_threshold = 30 # ไว้กว่า (จาก 50)

# ยากขึ้น
self.speed = 15             # เร็วขึ้น
self.gesture_threshold = 80 # ต้องโบกแรง
```

### ขนาดจอ/กริด

```python
SCREEN_WIDTH = 800    # จาก 600
SCREEN_HEIGHT = 800   # จาก 600
GRID_SIZE = 30        # จาก 20 (กริดใหญ่ขึ้น = ง่ายขึ้น)
```

---

## 🚀 ขยายความสามารถ

**Ideas:**
1. **Power-ups** - เพิ่มไอเทมพิเศษ (slow motion, invincible)
2. **Obstacles** - อุปสรรคในเกม
3. **Multiplayer** - 2 คนเล่นพร้อมกัน
4. **Different Modes** - โหมดต่างๆ (Classic, Maze, Time Attack)
5. **Themes** - ธีมต่างๆ (Neon, Retro, Space)
6. **Sound Effects** - เสียงประกอบ

---

## 📊 High Score Challenge

**ระดับความยาก:**
- 🥉 Bronze: 50+ คะแนน
- 🥈 Silver: 100+ คะแนน
- 🥇 Gold: 200+ คะแนน
- 💎 Diamond: 300+ คะแนน
- 👑 Legend: 500+ คะแนน

**คุณทำได้กี่คะแนน?** 🏆

---

## 🐛 Troubleshooting

### งูไม่เลี้ยว
- ตรวจสอบว่า gesture detector ทำงาน
- โบกมือให้ชัดเจนกว่า
- ลอง keyboard backup

### เกมช้า/กระตุก
- ลด FPS: `self.speed = 8`
- ปิดโปรแกรมอื่น
- ตรวจสอบ CPU/GPU usage

### Webcam ไม่เปิด
- ลอง `cv2.VideoCapture(1)`
- ตรวจสอบ permissions
- ทดสอบด้วยโปรแกรมอื่น

---

<div align="center">

**🐍 สนุกกับเกมงู! 🐍**

**"Old game, new way to play!"**

[⬅️ Workshop 5](../05_gesture_game/) | [➡️ Workshop 7](../07_virtual_drum/) | [🏠 หน้าหลัก](../../README.md)

</div>

---

**Made with 🐍 and ✋ | 2025**
