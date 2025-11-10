# 🎮 Workshop 5: เกมควบคุมด้วยท่าทาง (Gesture-Controlled Game)

> **"Why use keyboard when you can use your body!"** 🕺

---

## 🎯 วัตถุประสงค์

สร้างเกม **Flappy Bird** ที่ควบคุมด้วยท่าทาง!
- ✅ ยกมือขึ้น = นกบินขึ้น
- ✅ ลดมือลง = นกตก
- ✅ Real-time Pose Detection
- ✅ สนุก! 🎉

**Level:** ⭐⭐⭐ Advanced (แต่สนุกมาก!)
**เวลา:** 1-2 ชั่วโมง

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python pygame numpy
```

---

## 🚀 โค้ดเกม

### Part 1: Pose Detector

```python
"""
gesture_detector.py
ตรวจจับท่าทางด้วย YOLO12 Pose
"""

from ultralytics import YOLO
import cv2
import numpy as np

class GestureDetector:
    """ตรวจจับท่าทาง"""

    def __init__(self, model_path='yolo12n-pose.pt'):
        self.model = YOLO(model_path)

        # Keypoint indices
        # 0: nose, 5: left_shoulder, 6: right_shoulder
        # 7: left_elbow, 8: right_elbow, 9: left_wrist, 10: right_wrist
        self.NOSE = 0
        self.LEFT_SHOULDER = 5
        self.RIGHT_SHOULDER = 6
        self.LEFT_WRIST = 9
        self.RIGHT_WRIST = 10

        print("✅ Gesture Detector initialized")

    def detect(self, frame):
        """ตรวจจับท่าทาง"""
        results = self.model(frame, verbose=False)

        gesture = 'NEUTRAL'
        keypoints = None

        if len(results) > 0 and results[0].keypoints is not None:
            # ดึง keypoints
            kpts = results[0].keypoints.data[0]  # แค่คนแรก

            if len(kpts) > 0:
                keypoints = kpts.cpu().numpy()

                # ดึงตำแหน่ง
                nose = keypoints[self.NOSE][:2]
                left_wrist = keypoints[self.LEFT_WRIST][:2]
                right_wrist = keypoints[self.RIGHT_WRIST][:2]
                left_shoulder = keypoints[self.LEFT_SHOULDER][:2]
                right_shoulder = keypoints[self.RIGHT_SHOULDER][:2]

                # คำนวณความสูงไหล่เฉลี่ย
                shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2

                # คำนวณความสูงมือเฉลี่ย
                wrist_y = (left_wrist[1] + right_wrist[1]) / 2

                # ตรวจจับท่าทาง
                # ยกมือขึ้น = มือสูงกว่าไหล่
                if wrist_y < shoulder_y - 50:
                    gesture = 'UP'
                # ลดมือลง = มือต่ำกว่าไหล่
                elif wrist_y > shoulder_y + 50:
                    gesture = 'DOWN'
                else:
                    gesture = 'NEUTRAL'

        return gesture, keypoints

    def visualize(self, frame, gesture, keypoints):
        """แสดงผลลัพธ์"""
        vis = frame.copy()

        # วาด keypoints
        if keypoints is not None:
            for kpt in keypoints:
                x, y = int(kpt[0]), int(kpt[1])
                cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)

        # แสดงท่าทาง
        color = (0, 255, 0) if gesture != 'NEUTRAL' else (255, 255, 255)
        cv2.putText(vis, f"Gesture: {gesture}", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

        return vis
```

### Part 2: Flappy Bird Game

```python
"""
flappy_bird_gesture.py
เกม Flappy Bird ควบคุมด้วยท่าทาง!
"""

import pygame
import cv2
import numpy as np
from gesture_detector import GestureDetector
import random

# Initialize Pygame
pygame.init()

# Constants
SCREEN_WIDTH = 400
SCREEN_HEIGHT = 600
BIRD_X = 100
GRAVITY = 0.5
FLAP_STRENGTH = -10
PIPE_WIDTH = 70
PIPE_GAP = 200
PIPE_VELOCITY = 3

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 100, 255)
RED = (255, 0, 0)

class Bird:
    """นก Flappy"""

    def __init__(self):
        self.y = SCREEN_HEIGHT // 2
        self.velocity = 0
        self.size = 30

    def flap(self):
        """บินขึ้น"""
        self.velocity = FLAP_STRENGTH

    def update(self):
        """อัพเดทตำแหน่ง"""
        self.velocity += GRAVITY
        self.y += self.velocity

        # ไม่ให้บินเกินจอ
        if self.y < 0:
            self.y = 0
            self.velocity = 0
        if self.y > SCREEN_HEIGHT - self.size:
            self.y = SCREEN_HEIGHT - self.size
            self.velocity = 0

    def draw(self, screen):
        """วาดนก"""
        pygame.draw.circle(screen, BLUE, (BIRD_X, int(self.y)), self.size)
        # ตา
        pygame.draw.circle(screen, WHITE, (BIRD_X + 10, int(self.y) - 5), 5)
        pygame.draw.circle(screen, BLACK, (BIRD_X + 12, int(self.y) - 5), 2)

    def get_rect(self):
        """ดึง collision rect"""
        return pygame.Rect(
            BIRD_X - self.size,
            self.y - self.size,
            self.size * 2,
            self.size * 2
        )


class Pipe:
    """ท่อ"""

    def __init__(self, x):
        self.x = x
        self.gap_y = random.randint(150, SCREEN_HEIGHT - 150 - PIPE_GAP)
        self.passed = False

    def update(self):
        """อัพเดทตำแหน่ง"""
        self.x -= PIPE_VELOCITY

    def draw(self, screen):
        """วาดท่อ"""
        # ท่อบน
        pygame.draw.rect(screen, GREEN, (
            self.x, 0, PIPE_WIDTH, self.gap_y
        ))
        # ท่อล่าง
        pygame.draw.rect(screen, GREEN, (
            self.x, self.gap_y + PIPE_GAP,
            PIPE_WIDTH, SCREEN_HEIGHT - self.gap_y - PIPE_GAP
        ))

    def is_off_screen(self):
        """ออกจอหรือยัง"""
        return self.x < -PIPE_WIDTH

    def collides_with(self, bird):
        """ชนนกหรือเปล่า"""
        bird_rect = bird.get_rect()

        # ท่อบน
        top_pipe = pygame.Rect(self.x, 0, PIPE_WIDTH, self.gap_y)
        # ท่อล่าง
        bottom_pipe = pygame.Rect(
            self.x, self.gap_y + PIPE_GAP,
            PIPE_WIDTH, SCREEN_HEIGHT
        )

        return bird_rect.colliderect(top_pipe) or bird_rect.colliderect(bottom_pipe)


class FlappyBirdGame:
    """เกม Flappy Bird"""

    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Flappy Bird - Gesture Control")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.big_font = pygame.font.Font(None, 72)

        self.gesture_detector = GestureDetector()
        self.cap = cv2.VideoCapture(0)

        self.reset()

        print("🎮 Game initialized!")
        print("📸 Controls:")
        print("   - Raise hands UP = Bird flies up")
        print("   - Lower hands DOWN = Bird falls")
        print("   - Press SPACE to start/restart")
        print("   - Press Q to quit")

    def reset(self):
        """รีเซ็ตเกม"""
        self.bird = Bird()
        self.pipes = [Pipe(SCREEN_WIDTH + i * 200) for i in range(3)]
        self.score = 0
        self.game_over = False
        self.started = False

    def run(self):
        """รันเกม"""
        running = True

        while running:
            # อ่านเฟรมจาก webcam
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)  # Mirror

                # ตรวจจับท่าทาง
                gesture, keypoints = self.gesture_detector.detect(frame)

                # แสดงผล webcam
                vis_frame = self.gesture_detector.visualize(frame, gesture, keypoints)
                cv2.imshow('Gesture Control', vis_frame)

                # ควบคุมนก
                if self.started and not self.game_over:
                    if gesture == 'UP':
                        self.bird.flap()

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

            # Update
            if self.started and not self.game_over:
                self.update()

            # Draw
            self.draw()

            # FPS
            self.clock.tick(60)

            # ตรวจสอบ key press จาก OpenCV window
            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        pygame.quit()

    def update(self):
        """อัพเดทเกม"""
        # อัพเดทนก
        self.bird.update()

        # อัพเดทท่อ
        for pipe in self.pipes:
            pipe.update()

            # ชนท่อ = เกมจบ
            if pipe.collides_with(self.bird):
                self.game_over = True

            # ผ่านท่อ = ได้คะแนน
            if not pipe.passed and pipe.x + PIPE_WIDTH < BIRD_X:
                pipe.passed = True
                self.score += 1

        # เพิ่มท่อใหม่
        if self.pipes[-1].x < SCREEN_WIDTH - 200:
            self.pipes.append(Pipe(SCREEN_WIDTH))

        # ลบท่อที่ออกจอ
        self.pipes = [p for p in self.pipes if not p.is_off_screen()]

        # นกตกหรือบินเกินจอ = เกมจบ
        if self.bird.y <= 0 or self.bird.y >= SCREEN_HEIGHT - self.bird.size:
            self.game_over = True

    def draw(self):
        """วาดเกม"""
        # พื้นหลัง
        self.screen.fill((135, 206, 235))  # Sky blue

        if not self.started:
            # หน้าจอเริ่มต้น
            title = self.big_font.render("FLAPPY BIRD", True, WHITE)
            subtitle = self.font.render("Press SPACE to start", True, WHITE)
            gesture_text = self.font.render("Raise hands UP to fly!", True, WHITE)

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
            # วาดท่อ
            for pipe in self.pipes:
                pipe.draw(self.screen)

            # วาดนก
            self.bird.draw(self.screen)

            # แสดงคะแนน
            score_text = self.font.render(f"Score: {self.score}", True, WHITE)
            self.screen.blit(score_text, (10, 10))

            # Game over
            if self.game_over:
                game_over_text = self.big_font.render("GAME OVER", True, RED)
                restart_text = self.font.render("Press SPACE to restart", True, WHITE)
                final_score = self.font.render(f"Final Score: {self.score}", True, WHITE)

                self.screen.blit(game_over_text, (
                    SCREEN_WIDTH // 2 - game_over_text.get_width() // 2,
                    SCREEN_HEIGHT // 2 - 100
                ))
                self.screen.blit(final_score, (
                    SCREEN_WIDTH // 2 - final_score.get_width() // 2,
                    SCREEN_HEIGHT // 2
                ))
                self.screen.blit(restart_text, (
                    SCREEN_WIDTH // 2 - restart_text.get_width() // 2,
                    SCREEN_HEIGHT // 2 + 50
                ))

        pygame.display.flip()


def main():
    print("🎮 Flappy Bird - Gesture Control")
    print("="*50)

    game = FlappyBirdGame()
    game.run()

    print("\n👋 Thanks for playing!")


if __name__ == "__main__":
    main()
```

---

## 🎮 วิธีเล่น

### 1. รันเกม

```bash
python flappy_bird_gesture.py
```

### 2. การควบคุม

**ท่าทาง:**
- 🙌 **ยกมือขึ้น** (สูงกว่าไหล่) = นกบินขึ้น
- 👇 **ลดมือลง** (ต่ำกว่าไหล่) = นกตก
- 🤷 **ปล่อยปกติ** = นกตกตามแรงโน้มถ่วง

**คีย์บอร์ด:**
- `SPACE` - เริ่มเกม/รีสตาร์ท
- `Q` - ออกจากเกม

### 3. เป้าหมาย

- บินผ่านท่อให้ได้มากที่สุด
- อย่าให้ชนท่อ!
- อย่าให้นกตกหรือบินเกินจอ!

---

## 🎯 Features

✅ **Gesture Control** - ควบคุมด้วยท่าทาง (ไม่ต้องแตะคีย์บอร์ด!)
✅ **Real-time Pose Detection** - ตรวจจับท่าทางแบบ real-time
✅ **Score System** - นับคะแนน
✅ **Game Over & Restart** - รีเซ็ตเล่นใหม่ได้
✅ **Visual Feedback** - แสดงท่าทางที่ตรวจจับได้

---

## 💡 Tips สำหรับการเล่น

1. **แสงสว่าง** - ต้องมีแสงพอดี (ไม่มืดเกินไป)
2. **พื้นหลัง** - พื้นหลังไม่วุ่นวาย
3. **ระยะห่าง** - อยู่ห่างกล้อง ~1-2 เมตร
4. **ท่าชัดเจน** - ยกมือให้สูงพอ ลดให้ต่ำพอ
5. **ฝึก!** - ยิ่งเล่นยิ่งเก่ง! 💪

---

## 🔧 ปรับแต่งความยาก

แก้ไขค่าใน `flappy_bird_gesture.py`:

```python
# ง่ายขึ้น
GRAVITY = 0.3          # ลดจาก 0.5
PIPE_GAP = 250         # เพิ่มจาก 200
PIPE_VELOCITY = 2      # ลดจาก 3

# ยากขึ้น
GRAVITY = 0.7
PIPE_GAP = 150
PIPE_VELOCITY = 4
```

---

## 🚀 ขยายความสามารถ

**Ideas สำหรับพัฒนาต่อ:**

1. **เพิ่มท่าทาง** - กระโดด, หมุน
2. **Power-ups** - โล่, slow motion
3. **Multiplayer** - 2 คนเล่นพร้อมกัน
4. **Leaderboard** - บันทึกคะแนนสูงสุด
5. **ระดับความยาก** - Easy, Normal, Hard
6. **Themes** - เปลี่ยนธีม (space, underwater, etc.)

---

## 📊 ผลลัพธ์ที่คาดหวัง

- ✅ เกมทำงานได้ 60 FPS
- ✅ Pose detection ~30 FPS
- ✅ Gesture response < 100 ms
- ✅ สนุก! 🎉

---

## 🎓 สิ่งที่ได้เรียนรู้

✅ Pose Estimation with YOLO12
✅ การสร้างเกมด้วย Pygame
✅ Real-time gesture recognition
✅ การรวม AI เข้ากับเกม
✅ Collision detection
✅ Game development patterns

---

## 🐛 Troubleshooting

### ท่าทางไม่ตรวจจับได้
- ตรวจสอบแสง
- ย้ายให้ห่างพอดี
- เช็คว่าโมเดลโหลดถูกต้อง

### เกมกระตุก
- ลด FPS: `self.clock.tick(30)`
- ปิดโปรแกรมอื่น

### Webcam ไม่ทำงาน
- ลอง `cv2.VideoCapture(1)` หรือ `(2)`
- ตรวจสอบ permissions

---

<div align="center">

**🎮 สนุกกับการเล่น! 🎮**

**"Gaming + AI = Future!"**

[⬅️ Workshop 4](../04_anomaly_detection/) | [🏠 หน้าหลัก](../../README.md)

</div>

---

**Made with 🎮 and 🤖 | 2025**
