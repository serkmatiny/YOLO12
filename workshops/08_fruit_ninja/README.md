# 🍉 Workshop 8: Fruit Ninja - เฉือนผลไม้ด้วยมือ

> **"เฉือนผลไม้โดยไม่ต้องใช้มีด แค่มีมือก็เทพได้!"** 🍎✋💥

---

## 🎯 วัตถุประสงค์

สร้างเกม Fruit Ninja ที่เฉือนผลไม้ด้วยมือในอากาศ!
- ✅ ผลไม้ล่องลอยขึ้นมา
- ✅ สะบัดมือเฉือนผลไม้
- ✅ Combo System
- ✅ ระวังระเบิด! 💣
- ✅ Slow Motion Mode
- ✅ สนุกระเบิด! 🎮🔥

**Level:** ⭐⭐⭐⭐ Expert
**เวลา:** 2-3 ชั่วโมง
**สนุก:** 10/10! 🌟🌟🌟🌟🌟

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python pygame numpy
```

---

## 🚀 โค้ดเกม

### Part 1: Hand Slice Detector

```python
"""
slice_detector.py
ตรวจจับการสะบัดมือ (Slicing motion)
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque

class SliceDetector:
    """ตรวจจับการสะบัดมือ"""

    def __init__(self, model_path='yolo12n-pose.pt'):
        self.model = YOLO(model_path)

        # Keypoints
        self.LEFT_WRIST = 9
        self.RIGHT_WRIST = 10

        # Trail tracking
        self.trail_length = 10
        self.hand_trails = {
            'left': deque(maxlen=self.trail_length),
            'right': deque(maxlen=self.trail_length)
        }

        # Slice detection
        self.slice_threshold = 30  # pixels/frame (ความเร็วขั้นต่ำ)
        self.min_trail_length = 5  # จำนวน points ขั้นต่ำ

        print("✅ Slice Detector initialized")

    def detect(self, frame):
        """ตรวจจับมือและการสะบัด"""
        results = self.model(frame, verbose=False)

        hands = {'left': None, 'right': None}
        slices = []

        if len(results) > 0 and results[0].keypoints is not None:
            kpts = results[0].keypoints.data[0].cpu().numpy()

            if len(kpts) > 0:
                # ดึงตำแหน่งมือ
                left_wrist = kpts[self.LEFT_WRIST][:2]
                right_wrist = kpts[self.RIGHT_WRIST][:2]

                # เช็คว่ามีจริง
                for hand_name, wrist in [('left', left_wrist), ('right', right_wrist)]:
                    if wrist[0] > 0 and wrist[1] > 0:
                        hands[hand_name] = wrist
                        self.hand_trails[hand_name].append(wrist.copy())

                        # ตรวจจับการสะบัด
                        if len(self.hand_trails[hand_name]) >= self.min_trail_length:
                            slice_info = self.detect_slice(hand_name)
                            if slice_info:
                                slices.append(slice_info)

        return hands, slices

    def detect_slice(self, hand_name):
        """ตรวจจับการสะบัด"""
        trail = list(self.hand_trails[hand_name])

        if len(trail) < 2:
            return None

        # คำนวณความเร็วเฉลี่ย
        velocities = []
        for i in range(1, len(trail)):
            vel = np.linalg.norm(trail[i] - trail[i-1])
            velocities.append(vel)

        avg_velocity = np.mean(velocities)

        # ถ้าเร็วพอ = สะบัด!
        if avg_velocity > self.slice_threshold:
            # คำนวณทิศทางการสะบัด
            start = trail[0]
            end = trail[-1]
            direction = end - start
            angle = np.arctan2(direction[1], direction[0])

            return {
                'hand': hand_name,
                'trail': trail.copy(),
                'velocity': avg_velocity,
                'angle': angle,
                'start': start,
                'end': end
            }

        return None

    def visualize(self, frame, hands, slices):
        """แสดงผล"""
        vis = frame.copy()

        # วาด trail
        for hand_name in ['left', 'right']:
            if len(self.hand_trails[hand_name]) > 1:
                points = list(self.hand_trails[hand_name])
                color = (0, 255, 0) if hand_name == 'left' else (255, 0, 0)

                # วาดเส้นต่อ
                for i in range(1, len(points)):
                    thickness = int(1 + (i / len(points)) * 5)
                    cv2.line(vis,
                            tuple(points[i-1].astype(int)),
                            tuple(points[i].astype(int)),
                            color, thickness)

        # วาดมือ
        for hand_name, hand_pos in hands.items():
            if hand_pos is not None:
                color = (0, 255, 0) if hand_name == 'left' else (255, 0, 0)
                x, y = int(hand_pos[0]), int(hand_pos[1])
                cv2.circle(vis, (x, y), 20, color, -1)
                cv2.circle(vis, (x, y), 25, color, 3)

        # แสดง slice effect
        for slice in slices:
            # วาดเส้นสะบัด
            start = tuple(slice['start'].astype(int))
            end = tuple(slice['end'].astype(int))
            cv2.line(vis, start, end, (0, 255, 255), 5)

            # แสดงความเร็ว
            mid = ((start[0] + end[0])//2, (start[1] + end[1])//2)
            cv2.putText(vis, f"{slice['velocity']:.0f}",
                       mid, cv2.FONT_HERSHEY_SIMPLEX,
                       1, (0, 255, 255), 2)

        return vis
```

---

### Part 2: Fruit Ninja Game

```python
"""
fruit_ninja.py
เกม Fruit Ninja ด้วยมือ!
"""

import pygame
import cv2
import numpy as np
from slice_detector import SliceDetector
import random
import math

# Initialize
pygame.init()

# Constants
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
GRAVITY = 0.5

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 0, 0)
YELLOW = (255, 255, 0)

class Fruit:
    """ผลไม้"""

    TYPES = [
        {'name': 'apple', 'color': (255, 0, 0), 'emoji': '🍎', 'points': 10},
        {'name': 'orange', 'color': (255, 165, 0), 'emoji': '🍊', 'points': 10},
        {'name': 'watermelon', 'color': (0, 255, 0), 'emoji': '🍉', 'points': 15},
        {'name': 'banana', 'color': (255, 255, 0), 'emoji': '🍌', 'points': 10},
        {'name': 'pineapple', 'color': (255, 215, 0), 'emoji': '🍍', 'points': 20},
    ]

    def __init__(self, x=None, y=None):
        self.type = random.choice(self.TYPES)
        self.radius = 30

        # ตำแหน่งเริ่มต้น
        self.x = x if x is not None else random.randint(100, SCREEN_WIDTH-100)
        self.y = y if y is not None else SCREEN_HEIGHT + 50

        # Velocity
        self.vx = random.uniform(-5, 5)
        self.vy = random.uniform(-15, -10)

        # Rotation
        self.angle = 0
        self.rotation_speed = random.uniform(-10, 10)

        # State
        self.sliced = False
        self.slice_pieces = []

    def update(self):
        """อัพเดท"""
        if not self.sliced:
            # แรงโน้มถ่วง
            self.vy += GRAVITY
            self.x += self.vx
            self.y += self.vy

            # หมุน
            self.angle += self.rotation_speed

    def is_off_screen(self):
        """ออกจอหรือยัง"""
        return self.y > SCREEN_HEIGHT + 100

    def slice(self):
        """ถูกเฉือน!"""
        if not self.sliced:
            self.sliced = True

            # สร้างชิ้นส่วน
            for _ in range(2):
                piece = {
                    'x': self.x,
                    'y': self.y,
                    'vx': random.uniform(-5, 5),
                    'vy': random.uniform(-10, -5),
                    'angle': random.uniform(0, 360),
                    'rotation': random.uniform(-20, 20),
                    'alpha': 255
                }
                self.slice_pieces.append(piece)

    def update_pieces(self):
        """อัพเดทชิ้นส่วน"""
        for piece in self.slice_pieces:
            piece['vy'] += GRAVITY
            piece['x'] += piece['vx']
            piece['y'] += piece['vy']
            piece['angle'] += piece['rotation']
            piece['alpha'] = max(0, piece['alpha'] - 5)

    def draw(self, screen):
        """วาด"""
        if not self.sliced:
            # วาดผลไม้
            color = self.type['color']
            pos = (int(self.x), int(self.y))
            pygame.draw.circle(screen, color, pos, self.radius)

            # emoji (ถ้าใช้ font ที่รองรับ)
            font = pygame.font.Font(None, 60)
            text = font.render(self.type['emoji'], True, WHITE)
            text_rect = text.get_rect(center=pos)
            # screen.blit(text, text_rect)

            # วงขอบ
            pygame.draw.circle(screen, WHITE, pos, self.radius, 2)

        else:
            # วาดชิ้นส่วน
            for piece in self.slice_pieces:
                if piece['alpha'] > 0:
                    color = (*self.type['color'][:3], piece['alpha'])
                    pos = (int(piece['x']), int(piece['y']))
                    pygame.draw.circle(screen, self.type['color'], pos, self.radius//2)


class Bomb:
    """ระเบิด"""

    def __init__(self):
        self.x = random.randint(100, SCREEN_WIDTH-100)
        self.y = SCREEN_HEIGHT + 50
        self.vx = random.uniform(-3, 3)
        self.vy = random.uniform(-12, -10)
        self.radius = 30
        self.sliced = False
        self.exploded = False
        self.explosion_radius = 0

    def update(self):
        """อัพเดท"""
        if not self.sliced:
            self.vy += GRAVITY
            self.x += self.vx
            self.y += self.vy

        if self.exploded:
            self.explosion_radius += 10
            if self.explosion_radius > 200:
                return True  # ระเบิดเสร็จแล้ว

        return False

    def is_off_screen(self):
        """ออกจอหรือยัง"""
        return self.y > SCREEN_HEIGHT + 100

    def slice(self):
        """ถูกเฉือน = ระเบิด!"""
        if not self.sliced:
            self.sliced = True
            self.exploded = True

    def draw(self, screen):
        """วาด"""
        if not self.exploded:
            # วาดระเบิด
            pos = (int(self.x), int(self.y))
            pygame.draw.circle(screen, BLACK, pos, self.radius)
            pygame.draw.circle(screen, RED, pos, self.radius, 3)

            # ไส้
            fuse_end = (int(self.x), int(self.y - self.radius))
            pygame.draw.line(screen, (139, 69, 19), pos, fuse_end, 3)
            pygame.draw.circle(screen, RED, fuse_end, 5)

        else:
            # วาดระเบิด
            pos = (int(self.x), int(self.y))
            alpha = 255 - int((self.explosion_radius / 200) * 255)
            for r in range(int(self.explosion_radius), 0, -20):
                color_val = int(255 * (r / self.explosion_radius))
                pygame.draw.circle(screen, (255, color_val, 0), pos, r, 5)


class FruitNinjaGame:
    """เกม Fruit Ninja"""

    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Fruit Ninja - Hand Control")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 48)
        self.big_font = pygame.font.Font(None, 72)

        self.detector = SliceDetector()
        self.cap = cv2.VideoCapture(0)

        self.reset()

        print("🎮 Fruit Ninja initialized!")
        print("📸 Slice fruits with your hands!")

    def reset(self):
        """รีเซ็ต"""
        self.fruits = []
        self.bombs = []
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.lives = 3
        self.game_over = False
        self.started = False

        # Spawn timer
        self.spawn_timer = 0
        self.spawn_interval = 60  # frames

    def run(self):
        """รันเกม"""
        running = True

        while running:
            # Detect hands and slices
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                hands, slices = self.detector.detect(frame)

                # ประมวลผล slices
                if self.started and not self.game_over:
                    for slice in slices:
                        self.check_slices(slice)

                # แสดง webcam
                vis_frame = self.detector.visualize(frame, hands, slices)
                cv2.imshow('Slice Camera', vis_frame)

            # Events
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

            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        pygame.quit()

    def check_slices(self, slice_info):
        """ตรวจสอบการเฉือน"""
        # เช็คว่าเฉือนผลไม้หรือระเบิด
        sliced_any = False

        # เช็คผลไม้
        for fruit in self.fruits:
            if not fruit.sliced and self.is_slicing(slice_info, fruit):
                fruit.slice()
                self.score += fruit.type['points']
                self.combo += 1
                self.max_combo = max(self.max_combo, self.combo)
                sliced_any = True

        # เช็คระเบิด
        for bomb in self.bombs:
            if not bomb.sliced and self.is_slicing(slice_info, bomb):
                bomb.slice()
                self.lives -= 1
                self.combo = 0
                if self.lives <= 0:
                    self.game_over = True

        if not sliced_any:
            # ถ้าไม่ได้เฉือนอะไรเลย combo หาย
            pass  # หรือจะให้ combo หายก็ได้

    def is_slicing(self, slice_info, obj):
        """ตรวจสอบว่าเฉือนโดนไหม"""
        # ใช้ trail ของมือเช็คกับตำแหน่งวัตถุ
        trail = slice_info['trail']

        for point in trail:
            dist = math.hypot(point[0] - obj.x, point[1] - obj.y)
            if dist < obj.radius + 20:  # ระยะเผื่อ
                return True

        return False

    def update(self):
        """อัพเดท"""
        # Spawn ผลไม้/ระเบิด
        self.spawn_timer += 1
        if self.spawn_timer >= self.spawn_interval:
            self.spawn_timer = 0

            # 80% ผลไม้, 20% ระเบิด
            if random.random() < 0.8:
                self.fruits.append(Fruit())
            else:
                self.bombs.append(Bomb())

        # อัพเดทผลไม้
        for fruit in self.fruits[:]:
            fruit.update()
            fruit.update_pieces()

            if fruit.is_off_screen():
                if not fruit.sliced:
                    # พลาด! ลด combo
                    self.combo = 0
                    # อาจลด lives
                    # self.lives -= 1

                self.fruits.remove(fruit)

        # อัพเดทระเบิด
        for bomb in self.bombs[:]:
            done = bomb.update()

            if bomb.is_off_screen() or done:
                self.bombs.remove(bomb)

    def draw(self):
        """วาด"""
        # พื้นหลัง
        self.screen.fill((135, 206, 235))  # สีฟ้า

        if not self.started:
            # หน้าจอเริ่มต้น
            title = self.big_font.render("🍉 FRUIT NINJA", True, RED)
            subtitle = self.font.render("Slice fruits with your hands!", True, WHITE)
            start = self.font.render("Press SPACE to start", True, YELLOW)

            self.screen.blit(title, (SCREEN_WIDTH//2 - title.get_width()//2, 150))
            self.screen.blit(subtitle, (SCREEN_WIDTH//2 - subtitle.get_width()//2, 250))
            self.screen.blit(start, (SCREEN_WIDTH//2 - start.get_width()//2, 350))

        else:
            # วาดผลไม้และระเบิด
            for fruit in self.fruits:
                fruit.draw(self.screen)

            for bomb in self.bombs:
                bomb.draw(self.screen)

            # แสดง UI
            # Score
            score_text = self.font.render(f"Score: {self.score}", True, WHITE)
            self.screen.blit(score_text, (20, 20))

            # Combo
            if self.combo > 0:
                combo_text = self.font.render(f"Combo x{self.combo}!", True, YELLOW)
                self.screen.blit(combo_text, (SCREEN_WIDTH - combo_text.get_width() - 20, 20))

            # Lives
            lives_text = self.font.render(f"Lives: {'❤️' * self.lives}", True, RED)
            self.screen.blit(lives_text, (20, 70))

            # Game Over
            if self.game_over:
                overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
                overlay.set_alpha(200)
                overlay.fill(BLACK)
                self.screen.blit(overlay, (0, 0))

                game_over_text = self.big_font.render("GAME OVER", True, RED)
                score_text = self.font.render(f"Final Score: {self.score}", True, WHITE)
                combo_text = self.font.render(f"Max Combo: x{self.max_combo}", True, YELLOW)
                restart = self.font.render("Press SPACE to restart", True, WHITE)

                y = 150
                for text in [game_over_text, score_text, combo_text, restart]:
                    self.screen.blit(text, (SCREEN_WIDTH//2 - text.get_width()//2, y))
                    y += 80

        pygame.display.flip()


def main():
    print("🍉 Fruit Ninja - Hand Control")
    print("="*50)

    game = FruitNinjaGame()
    game.run()

    print("\n👋 Thanks for slicing!")


if __name__ == "__main__":
    main()
```

---

## 🎮 วิธีเล่น

```bash
python fruit_ninja.py
```

### การควบคุม

**มือ:**
- ✋ **สะบัดมือเร็วๆ** = เฉือนผลไม้!
- 💥 **ยิ่งเร็ว ยิ่งเทพ!**
- ⚠️ **อย่าเฉือนระเบิด!** 💣

**กติกา:**
- 🍎 เฉือนผลไม้ = ได้คะแนน
- 🔥 เฉือนต่อเนื่อง = Combo!
- 💣 เฉือนระเบิด = เสียชีวิต 1
- 😢 พลาดผลไม้ = Combo หาย
- ❤️ เสียชีวิตหมด = Game Over

---

## 🎯 Features

✅ **Hand Slicing** - เฉือนด้วยมือจริง!
✅ **5 ผลไม้** - หลากหลาย
✅ **Combo System** - ยิ่งต่อเนื่อง ยิ่งเทพ
✅ **Bombs** - ระวังระเบิด!
✅ **Lives System** - 3 ชีวิต
✅ **Beautiful Effects** - เอฟเฟกต์สวย

---

## 💡 เคล็ดลับ

1. **จังหวะ** - ดูการเคลื่อนที่ของผลไม้
2. **ความเร็ว** - สะบัดเร็วๆ
3. **ระวังระเบิด** - ดูดีๆ ก่อนเฉือน!
4. **Combo** - พยายามเฉือนต่อเนื่อง
5. **ฝึก** - ยิ่งเล่น ยิ่งเก่ง! 💪

**มุกตลก:**
> "เฉือนผลไม้เสมือน = ออกกำลังกาย + ไม่ต้องซื้อผลไม้!
> ประหยัดตังค์! 😂🍎💸"

---

<div align="center">

**🍉 Happy Slicing! 🍉**

[⬅️ Workshop 7](../07_virtual_drum/) | [➡️ Workshop 9](../09_dance_game/) | [🏠 หน้าหลัก](../../README.md)

</div>

---

**Made with 🍎 and ✋💥 | 2025**
