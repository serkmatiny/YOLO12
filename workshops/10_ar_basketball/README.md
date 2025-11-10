# 🏀 Workshop 10: AR Basketball - ยิงบาสเก็ตบอลเสมือน

> **"ยิงบาสไม่ต้องมีบาส แค่มีมือก็พอ!"** 🏀✋

---

## 🎯 วัตถุประสงค์

สร้างเกมบาสเก็ตบอลเสมือนจริง!
- ✅ ทำท่ายิง = บอลบิน
- ✅ ฟิสิกส์จริง (ตามกฎแรงโน้มถ่วง)
- ✅ ยิงเข้าห่วง = ได้คะแนน
- ✅ Multiplayer (2 players)
- ✅ Power meter
- ✅ สนุกสุดๆ! 🏆

**Level:** ⭐⭐⭐⭐ Expert
**เวลา:** 3-4 ชั่วโมง
**สนุก:** 🔥🔥🔥/10!

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python pygame numpy
```

---

## 🚀 โค้ดเกม

### Part 1: Shooting Detector

```python
"""
shooting_detector.py
ตรวจจับท่ายิงบาสเก็ตบอล
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque

class ShootingDetector:
    """ตรวจจับท่ายิง"""

    def __init__(self, model_path='yolo12n-pose.pt'):
        self.model = YOLO(model_path)

        # Keypoints
        self.LEFT_WRIST = 9
        self.RIGHT_WRIST = 10
        self.LEFT_ELBOW = 7
        self.RIGHT_ELBOW = 8
        self.LEFT_SHOULDER = 5
        self.RIGHT_SHOULDER = 6

        # Shooting detection
        self.hand_history = {'left': deque(maxlen=10), 'right': deque(maxlen=10)}
        self.shoot_threshold = 40  # pixels/frame
        self.last_shoot_time = 0
        self.shoot_cooldown = 1.0  # seconds

        print("✅ Shooting Detector initialized")

    def detect(self, frame):
        """ตรวจจับมือและการยิง"""
        results = self.model(frame, verbose=False)

        hands = {'left': None, 'right': None}
        shoot = None

        if len(results) > 0 and results[0].keypoints is not None:
            kpts = results[0].keypoints.data[0].cpu().numpy()

            if len(kpts) > 0:
                # ดึงตำแหน่งมือ
                l_wrist = kpts[self.LEFT_WRIST][:2]
                r_wrist = kpts[self.RIGHT_WRIST][:2]
                l_elbow = kpts[self.LEFT_ELBOW][:2]
                r_elbow = kpts[self.RIGHT_ELBOW][:2]
                l_shoulder = kpts[self.LEFT_SHOULDER][:2]
                r_shoulder = kpts[self.RIGHT_SHOULDER][:2]

                # ตรวจสอบมือ
                for hand_name, wrist, elbow, shoulder in [
                    ('left', l_wrist, l_elbow, l_shoulder),
                    ('right', r_wrist, r_elbow, r_shoulder)
                ]:
                    if wrist[0] > 0 and wrist[1] > 0:
                        hands[hand_name] = wrist
                        self.hand_history[hand_name].append(wrist.copy())

                        # ตรวจจับการยิง (มือเคลื่อนที่ขึ้นเร็วๆ)
                        if len(self.hand_history[hand_name]) >= 5:
                            shoot_info = self.detect_shoot(hand_name, wrist, elbow, shoulder)
                            if shoot_info:
                                shoot = shoot_info

        return hands, shoot

    def detect_shoot(self, hand_name, wrist, elbow, shoulder):
        """ตรวจจับการยิง"""
        import time

        # เช็ค cooldown
        current_time = time.time()
        if current_time - self.last_shoot_time < self.shoot_cooldown:
            return None

        history = list(self.hand_history[hand_name])

        if len(history) < 3:
            return None

        # ตรวจจับการเคลื่อนที่ขึ้น + เร็ว
        velocities = []
        for i in range(1, len(history)):
            dy = history[i-1][1] - history[i][1]  # ขึ้น = dy > 0
            velocities.append(dy)

        avg_vel = np.mean(velocities)

        # เช็คว่ามือเหนือไหล่ (ท่าเตรียมยิง)
        if wrist[1] < shoulder[1]:
            # และเคลื่อนที่ขึ้นเร็ว
            if avg_vel > self.shoot_threshold:
                self.last_shoot_time = current_time

                # คำนวณพลังยิง (ตามความเร็ว)
                power = min(100, avg_vel)

                # คำนวณทิศทาง (จากศอก → มือ)
                direction = wrist - elbow
                angle = np.arctan2(-direction[1], direction[0])  # -y เพราะ screen coordinates

                return {
                    'hand': hand_name,
                    'power': power,
                    'angle': angle,
                    'position': wrist.copy()
                }

        return None

    def visualize(self, frame, hands, shoot):
        """แสดงผล"""
        vis = frame.copy()

        # วาดมือ
        for hand_name, hand_pos in hands.items():
            if hand_pos is not None:
                color = (0, 255, 0) if hand_name == 'left' else (255, 0, 0)
                x, y = int(hand_pos[0]), int(hand_pos[1])

                # มือ
                cv2.circle(vis, (x, y), 15, color, -1)

                # Trail
                if len(self.hand_history[hand_name]) > 1:
                    points = list(self.hand_history[hand_name])
                    for i in range(1, len(points)):
                        pt1 = tuple(points[i-1].astype(int))
                        pt2 = tuple(points[i].astype(int))
                        cv2.line(vis, pt1, pt2, color, 2)

        # แสดง shoot effect
        if shoot:
            pos = tuple(shoot['position'].astype(int))
            power = shoot['power']

            # วงกลมขยาย
            cv2.circle(vis, pos, int(20 + power/2), (0, 255, 255), 3)

            # แสดงพลัง
            cv2.putText(vis, f"SHOOT! Power: {power:.0f}",
                       (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

        return vis
```

---

### Part 2: AR Basketball Game

```python
"""
ar_basketball.py
เกมบาสเก็ตบอล AR!
"""

import pygame
import cv2
import numpy as np
from shooting_detector import ShootingDetector
import math
import random

# Initialize
pygame.init()

# Constants
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
GRAVITY = 0.3
BALL_RADIUS = 15
HOOP_X = SCREEN_WIDTH // 2
HOOP_Y = 150
HOOP_RADIUS = 60

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
ORANGE = (255, 165, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)

class Ball:
    """ลูกบาส"""

    def __init__(self, x, y, vx, vy):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.radius = BALL_RADIUS
        self.trail = []
        self.scored = False
        self.active = True

    def update(self):
        """อัพเดท"""
        if self.active:
            # แรงโน้มถ่วง
            self.vy += GRAVITY

            # เคลื่อนที่
            self.x += self.vx
            self.y += self.vy

            # Trail
            self.trail.append((int(self.x), int(self.y)))
            if len(self.trail) > 20:
                self.trail.pop(0)

            # ชนขอบ
            if self.x < self.radius or self.x > SCREEN_WIDTH - self.radius:
                self.vx *= -0.8
                self.x = max(self.radius, min(SCREEN_WIDTH - self.radius, self.x))

            if self.y < self.radius:
                self.vy *= -0.8
                self.y = self.radius

            # ตกพื้น
            if self.y > SCREEN_HEIGHT:
                self.active = False

    def check_hoop(self):
        """เช็คว่าเข้าห่วงหรือไม่"""
        if self.scored:
            return False

        # เช็คว่าผ่านห่วง (จากบน)
        dist = math.hypot(self.x - HOOP_X, self.y - HOOP_Y)

        # ถ้าใกล้ห่วง และ กำลังตก และ ยังไม่เคยได้คะแนน
        if dist < HOOP_RADIUS - self.radius and self.vy > 0 and not self.scored:
            self.scored = True
            return True

        return False

    def draw(self, screen):
        """วาด"""
        if self.active:
            # Trail
            for i in range(1, len(self.trail)):
                alpha = int(255 * (i / len(self.trail)))
                pygame.draw.line(screen, (ORANGE[0], ORANGE[1], ORANGE[2]),
                               self.trail[i-1], self.trail[i], 2)

            # Ball
            pos = (int(self.x), int(self.y))
            pygame.draw.circle(screen, ORANGE, pos, self.radius)

            # ลายบาส
            pygame.draw.arc(screen, BLACK, (pos[0]-self.radius, pos[1]-self.radius,
                            self.radius*2, self.radius*2), 0, math.pi, 2)
            pygame.draw.arc(screen, BLACK, (pos[0]-self.radius, pos[1]-self.radius,
                            self.radius*2, self.radius*2), math.pi, 2*math.pi, 2)


class ARBasketballGame:
    """เกมบาส AR"""

    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("AR Basketball")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 48)
        self.big_font = pygame.font.Font(None, 72)

        self.detector = ShootingDetector()
        self.cap = cv2.VideoCapture(0)

        self.reset()

        print("🎮 AR Basketball initialized!")
        print("📸 Shoot basketballs by raising your hands!")

    def reset(self):
        """รีเซ็ต"""
        self.balls = []
        self.score = 0
        self.shots = 0
        self.started = False
        self.game_over = False

        # Timer
        self.time_limit = 60  # seconds
        self.start_time = None
        self.time_left = self.time_limit

    def run(self):
        """รันเกม"""
        running = True

        while running:
            # Detect shooting
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                hands, shoot = self.detector.detect(frame)

                # ประมวลผลการยิง
                if self.started and not self.game_over and shoot:
                    self.shoot_ball(shoot)

                # แสดง webcam
                vis_frame = self.detector.visualize(frame, hands, shoot)
                cv2.imshow('Basketball Camera', vis_frame)

            # Events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        if not self.started:
                            self.start_game()
                        elif self.game_over:
                            self.reset()

                    if event.key == pygame.K_q:
                        running = False

                    # Manual shooting (keyboard backup)
                    if self.started and not self.game_over:
                        if event.key == pygame.K_s:
                            fake_shoot = {
                                'hand': 'right',
                                'power': 60,
                                'angle': math.radians(70),
                                'position': np.array([SCREEN_WIDTH//2, SCREEN_HEIGHT-100])
                            }
                            self.shoot_ball(fake_shoot)

            # Update
            if self.started and not self.game_over:
                self.update()

            # Draw
            self.draw()

            # FPS
            self.clock.tick(60)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        pygame.quit()

    def start_game(self):
        """เริ่มเกม"""
        self.started = True
        import time
        self.start_time = time.time()

    def shoot_ball(self, shoot_info):
        """ยิงบอล"""
        # คำนวณความเร็วจากพลังและมุม
        power = shoot_info['power']
        angle = shoot_info['angle']

        # แปลงเป็นความเร็ว
        speed = power / 5  # ปรับให้เหมาะสม
        vx = speed * math.cos(angle)
        vy = speed * math.sin(angle)

        # ตำแหน่งเริ่มต้น (จากมือ)
        # แต่ในเกม เราจะใช้ตำแหน่งคงที่ (ล่างจอ)
        start_x = SCREEN_WIDTH // 2
        start_y = SCREEN_HEIGHT - 50

        # สร้างบอล
        ball = Ball(start_x, start_y, vx, vy)
        self.balls.append(ball)

        self.shots += 1

    def update(self):
        """อัพเดท"""
        import time

        # อัพเดทเวลา
        elapsed = time.time() - self.start_time
        self.time_left = max(0, self.time_limit - elapsed)

        if self.time_left <= 0:
            self.game_over = True

        # อัพเดทบอล
        for ball in self.balls[:]:
            ball.update()

            # เช็คเข้าห่วง
            if ball.check_hoop():
                self.score += 1

            # ลบบอลที่ไม่ active
            if not ball.active:
                self.balls.remove(ball)

    def draw(self):
        """วาด"""
        # พื้นหลัง
        self.screen.fill((135, 206, 250))  # Sky blue

        # พื้น
        pygame.draw.rect(self.screen, (34, 139, 34),
                        (0, SCREEN_HEIGHT - 100, SCREEN_WIDTH, 100))

        if not self.started:
            # หน้าจอเริ่มต้น
            title = self.big_font.render("🏀 AR BASKETBALL", True, ORANGE)
            subtitle = self.font.render("Shoot by raising your hands!", True, WHITE)
            start = self.font.render("Press SPACE to start", True, WHITE)

            y = 150
            for text in [title, subtitle, start]:
                self.screen.blit(text, (SCREEN_WIDTH//2 - text.get_width()//2, y))
                y += 80

        else:
            # วาดห่วง
            self.draw_hoop()

            # วาดบอล
            for ball in self.balls:
                ball.draw(self.screen)

            # UI
            # Score
            score_text = self.font.render(f"Score: {self.score}/{self.shots}", True, WHITE)
            self.screen.blit(score_text, (20, 20))

            # Time
            time_text = self.font.render(f"Time: {int(self.time_left)}s", True, WHITE)
            self.screen.blit(time_text, (SCREEN_WIDTH - time_text.get_width() - 20, 20))

            # Accuracy
            if self.shots > 0:
                accuracy = (self.score / self.shots) * 100
                acc_text = self.font.render(f"Accuracy: {accuracy:.0f}%", True, ORANGE)
                self.screen.blit(acc_text, (20, 70))

            # Game Over
            if self.game_over:
                overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
                overlay.set_alpha(200)
                overlay.fill(BLACK)
                self.screen.blit(overlay, (0, 0))

                game_over_text = self.big_font.render("TIME'S UP!", True, RED)
                score_text = self.font.render(f"Final Score: {self.score}/{self.shots}", True, WHITE)

                if self.shots > 0:
                    accuracy = (self.score / self.shots) * 100
                    acc_text = self.font.render(f"Accuracy: {accuracy:.0f}%", True, ORANGE)
                else:
                    acc_text = self.font.render("No shots taken!", True, WHITE)

                restart = self.font.render("Press SPACE to restart", True, WHITE)

                y = 150
                for text in [game_over_text, score_text, acc_text, restart]:
                    self.screen.blit(text, (SCREEN_WIDTH//2 - text.get_width()//2, y))
                    y += 80

        pygame.display.flip()

    def draw_hoop(self):
        """วาดห่วง"""
        # Backboard
        pygame.draw.rect(self.screen, WHITE,
                        (HOOP_X - 80, HOOP_Y - 100, 160, 100), 3)

        # Hoop
        pygame.draw.circle(self.screen, RED,
                          (HOOP_X, HOOP_Y), HOOP_RADIUS, 5)

        # Net
        for i in range(8):
            angle = (i / 8) * 2 * math.pi
            x = HOOP_X + HOOP_RADIUS * math.cos(angle)
            y = HOOP_Y + HOOP_RADIUS * math.sin(angle)
            pygame.draw.line(self.screen, WHITE,
                           (HOOP_X, HOOP_Y),
                           (x, y + 30), 1)


def main():
    print("🏀 AR Basketball")
    print("="*50)

    game = ARBasketballGame()
    game.run()

    print("\n👋 Thanks for playing!")


if __name__ == "__main__":
    main()
```

---

## 🎮 วิธีเล่น

```bash
python ar_basketball.py
```

### การเล่น

**มือ:**
- 🏀 **ยกมือขึ้นเร็วๆ** = ยิงบอล!
- 💪 **ยิ่งเร็ว ยิ่งแรง!**
- 🎯 **เล็งให้ดี เข้าห่วง!**

**คีย์บอร์ด (สำรอง):**
- `S` - ยิง
- `SPACE` - เริ่ม/รีสตาร์ท
- `Q` - ออก

### กติกา

- 🏀 ยิงเข้าห่วง = 1 คะแนน
- ⏰ เวลา 60 วินาที
- 📊 ดู Accuracy (ความแม่นยำ)
- 🏆 ทำคะแนนให้สูงที่สุด!

---

## 🎯 Features

✅ **Realistic Physics** - ฟิสิกส์จริง (แรงโน้มถ่วง, การชน)
✅ **Hand Shooting** - ยิงด้วยมือจริง
✅ **Power System** - พลังขึ้นกับความเร็วมือ
✅ **Timer** - 60 วินาที
✅ **Accuracy Tracking** - วัดความแม่นยำ
✅ **Beautiful Trail** - เส้นลูกบอลสวย

---

## 💡 เคล็ดลับ

1. **Timing** - ยิงเมื่อมือสูงพอ
2. **พลัง** - ยกมือเร็วๆ = แรงขึ้น
3. **มุม** - ทิศทางมือ = มุมยิง
4. **ฝึก** - ฝึกหาพลังและมุมที่เหมาะสม
5. **Consistency** - ยิงแบบเดิมๆ = แม่นขึ้น! 🎯

**มุกตลก:**
> "ยิงบาสเสมือน = ออกกำลังกาย + เล่นบาส
> ไม่ต้องไปสนาม! 🏀😂"

---

## 🚀 ขยายความสามารถ

**Ideas:**
1. **Moving Hoop** - ห่วงเคลื่อนที่
2. **Wind** - ลมพัด
3. **Obstacles** - อุปสรรค
4. **Different Hoops** - ห่วงหลายขนาด
5. **Multiplayer** - แข่งกัน 2 คน
6. **3-Point Line** - แต้ม 3 แต้ม

---

<div align="center">

**🏀 Shoot for the stars! 🏀**

**"Every shot you don't take is a shot you miss!"**

[⬅️ Workshop 9](../09_dance_game/) | [🏠 หน้าหลัก](../../README.md)

</div>

---

**Made with 🏀 and 🎯 | 2025**
