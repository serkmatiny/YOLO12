# 💃 Workshop 9: Dance Dance Revolution - เต้นตามจังหวะ

> **"เต้นตามโน้ต ท่าถูกต้อง ได้คะแนน!"** 🕺💃🎵

---

## 🎯 วัตถุประสงค์

สร้างเกมเต้นที่ตรวจจับท่าทางตัว!
- ✅ โน้ตเต้นตกลงมา
- ✅ ทำท่าตามโน้ต
- ✅ ท่าถูก = ได้คะแนน
- ✅ เพลง 3 เพลง
- ✅ Difficulty: Easy, Normal, Hard
- ✅ สนุกมาก! 💯

**Level:** ⭐⭐⭐⭐ Expert
**เวลา:** 3-4 ชั่วโมง
**สนุก:** 100/10! 🎶✨

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python pygame numpy
```

---

## 🚀 โค้ดเกม

### Part 1: Pose Dance Detector

```python
"""
dance_detector.py
ตรวจจับท่าเต้น
"""

from ultralytics import YOLO
import cv2
import numpy as np
import math

class DanceDetector:
    """ตรวจจับท่าเต้น"""

    # Define poses
    POSES = {
        'stand': '🕴️',
        'left_hand_up': '🙋‍♂️',
        'right_hand_up': '🙋',
        'both_hands_up': '🙌',
        'squat': '🧎',
        'jump': '🤸'
    }

    def __init__(self, model_path='yolo12n-pose.pt'):
        self.model = YOLO(model_path)

        # Keypoints indices
        self.NOSE = 0
        self.LEFT_SHOULDER = 5
        self.RIGHT_SHOULDER = 6
        self.LEFT_ELBOW = 7
        self.RIGHT_ELBOW = 8
        self.LEFT_WRIST = 9
        self.RIGHT_WRIST = 10
        self.LEFT_HIP = 11
        self.RIGHT_HIP = 12
        self.LEFT_KNEE = 13
        self.RIGHT_KNEE = 14

        print("✅ Dance Detector initialized")

    def detect(self, frame):
        """ตรวจจับท่า"""
        results = self.model(frame, verbose=False)

        pose = 'stand'
        keypoints = None
        confidence = 0.0

        if len(results) > 0 and results[0].keypoints is not None:
            kpts = results[0].keypoints.data[0].cpu().numpy()

            if len(kpts) > 0:
                keypoints = kpts

                # วิเคราะห์ท่า
                pose, confidence = self.analyze_pose(keypoints)

        return pose, keypoints, confidence

    def analyze_pose(self, kpts):
        """วิเคราะห์ท่า"""
        # ดึงตำแหน่งสำคัญ
        nose = kpts[self.NOSE][:2]
        l_shoulder = kpts[self.LEFT_SHOULDER][:2]
        r_shoulder = kpts[self.RIGHT_SHOULDER][:2]
        l_wrist = kpts[self.LEFT_WRIST][:2]
        r_wrist = kpts[self.RIGHT_WRIST][:2]
        l_hip = kpts[self.LEFT_HIP][:2]
        r_hip = kpts[self.RIGHT_HIP][:2]
        l_knee = kpts[self.LEFT_KNEE][:2]
        r_knee = kpts[self.RIGHT_KNEE][:2]

        shoulder_y = (l_shoulder[1] + r_shoulder[1]) / 2
        hip_y = (l_hip[1] + r_hip[1]) / 2

        # 1. Both hands up
        if (l_wrist[1] < l_shoulder[1] - 50 and
            r_wrist[1] < r_shoulder[1] - 50):
            return 'both_hands_up', 0.9

        # 2. Left hand up
        if l_wrist[1] < l_shoulder[1] - 50:
            return 'left_hand_up', 0.85

        # 3. Right hand up
        if r_wrist[1] < r_shoulder[1] - 50:
            return 'right_hand_up', 0.85

        # 4. Squat (เข่าสูงกว่าปกติ)
        knee_avg_y = (l_knee[1] + r_knee[1]) / 2
        if knee_avg_y < hip_y + 30:  # เข่าใกล้สะโพก = นั่ง
            return 'squat', 0.8

        # 5. Jump (ตัวสูงขึ้น - อาจต้องเทียบกับ frame ก่อนหน้า)
        # (simplified - ใช้ nose สูงกว่าปกติ)

        # Default: stand
        return 'stand', 0.7

    def visualize(self, frame, pose, keypoints, confidence):
        """แสดงผล"""
        vis = frame.copy()

        # วาด skeleton
        if keypoints is not None:
            # วาด keypoints
            for kpt in keypoints:
                x, y = int(kpt[0]), int(kpt[1])
                if x > 0 and y > 0:
                    cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)

            # วาดเส้นเชื่อม (skeleton)
            connections = [
                (self.LEFT_SHOULDER, self.RIGHT_SHOULDER),
                (self.LEFT_SHOULDER, self.LEFT_ELBOW),
                (self.LEFT_ELBOW, self.LEFT_WRIST),
                (self.RIGHT_SHOULDER, self.RIGHT_ELBOW),
                (self.RIGHT_ELBOW, self.RIGHT_WRIST),
                (self.LEFT_SHOULDER, self.LEFT_HIP),
                (self.RIGHT_SHOULDER, self.RIGHT_HIP),
                (self.LEFT_HIP, self.RIGHT_HIP),
                (self.LEFT_HIP, self.LEFT_KNEE),
                (self.LEFT_KNEE, 15),  # left ankle
                (self.RIGHT_HIP, self.RIGHT_KNEE),
                (self.RIGHT_KNEE, 16),  # right ankle
            ]

            for i, j in connections:
                if i < len(keypoints) and j < len(keypoints):
                    pt1 = tuple(keypoints[i][:2].astype(int))
                    pt2 = tuple(keypoints[j][:2].astype(int))

                    if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                        cv2.line(vis, pt1, pt2, (0, 255, 255), 2)

        # แสดงท่า
        pose_emoji = self.POSES.get(pose, '❓')
        pose_text = f"{pose_emoji} {pose.replace('_', ' ').title()}"
        cv2.putText(vis, pose_text, (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # แสดง confidence
        conf_text = f"Confidence: {confidence*100:.0f}%"
        cv2.putText(vis, conf_text, (10, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return vis
```

---

### Part 2: Dance Game

```python
"""
dance_game.py
เกมเต้น DDR style!
"""

import pygame
import cv2
import numpy as np
from dance_detector import DanceDetector
import random
import time

# Initialize
pygame.init()
pygame.mixer.init()

# Constants
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
NOTE_SPEED = 3
HIT_ZONE_Y = 500

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
YELLOW = (255, 255, 0)
BLUE = (0, 100, 255)

class Note:
    """โน้ตเต้น"""

    def __init__(self, pose, lane, speed=NOTE_SPEED):
        self.pose = pose
        self.lane = lane
        self.y = 0
        self.speed = speed
        self.hit = False
        self.missed = False

    def update(self):
        """อัพเดท"""
        self.y += self.speed

    def is_hittable(self):
        """อยู่ในโซนตีได้หรือไม่"""
        return HIT_ZONE_Y - 50 <= self.y <= HIT_ZONE_Y + 50

    def is_missed(self):
        """พลาดแล้ว"""
        return self.y > HIT_ZONE_Y + 100

    def draw(self, screen, x):
        """วาด"""
        if not self.hit:
            # สี
            colors = {
                'stand': WHITE,
                'left_hand_up': BLUE,
                'right_hand_up': RED,
                'both_hands_up': YELLOW,
                'squat': GREEN,
            }
            color = colors.get(self.pose, WHITE)

            # วาดโน้ต
            pygame.draw.circle(screen, color, (x, int(self.y)), 30)
            pygame.draw.circle(screen, WHITE, (x, int(self.y)), 30, 3)

            # emoji
            emoji = DanceDetector.POSES.get(self.pose, '❓')
            font = pygame.font.Font(None, 48)
            text = font.render(emoji, True, BLACK)
            text_rect = text.get_rect(center=(x, int(self.y)))
            screen.blit(text, text_rect)


class Song:
    """เพลง"""

    def __init__(self, name, bpm, notes):
        self.name = name
        self.bpm = bpm
        self.notes = notes  # [(time, pose), ...]
        self.duration = max(n[0] for n in notes) + 5 if notes else 10


# Define songs
SONGS = [
    Song("Easy Song", 120, [
        (1.0, 'left_hand_up'),
        (2.0, 'right_hand_up'),
        (3.0, 'left_hand_up'),
        (4.0, 'both_hands_up'),
        (5.0, 'squat'),
        (6.0, 'left_hand_up'),
        (7.0, 'right_hand_up'),
        (8.0, 'both_hands_up'),
    ]),

    Song("Medium Song", 140, [
        (0.5, 'left_hand_up'),
        (1.0, 'right_hand_up'),
        (1.5, 'left_hand_up'),
        (2.0, 'both_hands_up'),
        (2.5, 'squat'),
        (3.0, 'right_hand_up'),
        (3.5, 'left_hand_up'),
        (4.0, 'both_hands_up'),
        (4.5, 'squat'),
        (5.0, 'left_hand_up'),
    ]),

    Song("Hard Song", 160, [
        (0.3, 'left_hand_up'),
        (0.6, 'right_hand_up'),
        (0.9, 'both_hands_up'),
        (1.2, 'squat'),
        (1.5, 'left_hand_up'),
        (1.8, 'right_hand_up'),
        (2.1, 'both_hands_up'),
        (2.4, 'squat'),
        (2.7, 'left_hand_up'),
        (3.0, 'right_hand_up'),
    ])
]


class DanceGame:
    """เกมเต้น"""

    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Dance Dance Revolution")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.big_font = pygame.font.Font(None, 72)

        self.detector = DanceDetector()
        self.cap = cv2.VideoCapture(0)

        # Game state
        self.state = 'menu'  # 'menu', 'playing', 'result'
        self.selected_song = 0

        self.reset()

        print("🎮 Dance Game initialized!")

    def reset(self):
        """รีเซ็ต"""
        self.notes = []
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfect = 0
        self.good = 0
        self.miss = 0

        self.song_time = 0
        self.song_start_time = None
        self.spawned_notes = set()

    def run(self):
        """รันเกม"""
        running = True

        while running:
            # Detect pose
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                pose, keypoints, confidence = self.detector.detect(frame)

                # แสดง webcam
                vis_frame = self.detector.visualize(frame, pose, keypoints, confidence)
                cv2.imshow('Dance Camera', vis_frame)

                # ใช้ pose ในเกม
                if self.state == 'playing':
                    self.current_pose = pose

            # Events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False

                    if self.state == 'menu':
                        if event.key == pygame.K_UP:
                            self.selected_song = (self.selected_song - 1) % len(SONGS)
                        elif event.key == pygame.K_DOWN:
                            self.selected_song = (self.selected_song + 1) % len(SONGS)
                        elif event.key == pygame.K_RETURN:
                            self.start_song(SONGS[self.selected_song])

                    elif self.state == 'result':
                        if event.key == pygame.K_RETURN:
                            self.state = 'menu'

            # Update
            if self.state == 'playing':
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

    def start_song(self, song):
        """เริ่มเพลง"""
        self.state = 'playing'
        self.current_song = song
        self.reset()
        self.song_start_time = time.time()
        self.current_pose = 'stand'

    def update(self):
        """อัพเดท"""
        # เวลาเพลง
        self.song_time = time.time() - self.song_start_time

        # Spawn notes
        for note_time, pose in self.current_song.notes:
            if note_time not in self.spawned_notes and self.song_time >= note_time - 3:
                # spawn 3 วินาทีก่อนเวลา
                self.notes.append(Note(pose, 0))
                self.spawned_notes.add(note_time)

        # อัพเดทโน้ต
        for note in self.notes[:]:
            note.update()

            # เช็คการตี
            if note.is_hittable() and not note.hit and note.pose == self.current_pose:
                note.hit = True

                # คะแนน
                hit_accuracy = abs(note.y - HIT_ZONE_Y)
                if hit_accuracy < 20:
                    self.score += 100
                    self.perfect += 1
                    self.combo += 1
                elif hit_accuracy < 50:
                    self.score += 50
                    self.good += 1
                    self.combo += 1
                else:
                    self.combo = 0

                self.max_combo = max(self.max_combo, self.combo)

            # เช็คพลาด
            if note.is_missed() and not note.hit and not note.missed:
                note.missed = True
                self.miss += 1
                self.combo = 0

            # ลบโน้ตที่ผ่านไป
            if note.y > SCREEN_HEIGHT:
                self.notes.remove(note)

        # เช็คจบเพลง
        if self.song_time > self.current_song.duration and len(self.notes) == 0:
            self.state = 'result'

    def draw(self):
        """วาด"""
        self.screen.fill(BLACK)

        if self.state == 'menu':
            self.draw_menu()
        elif self.state == 'playing':
            self.draw_playing()
        elif self.state == 'result':
            self.draw_result()

        pygame.display.flip()

    def draw_menu(self):
        """วาดเมนู"""
        title = self.big_font.render("💃 DANCE GAME 💃", True, WHITE)
        self.screen.blit(title, (SCREEN_WIDTH//2 - title.get_width()//2, 100))

        subtitle = self.font.render("Select Song:", True, WHITE)
        self.screen.blit(subtitle, (SCREEN_WIDTH//2 - subtitle.get_width()//2, 200))

        # แสดงเพลง
        for i, song in enumerate(SONGS):
            color = YELLOW if i == self.selected_song else WHITE
            song_text = self.font.render(f"{song.name} (BPM: {song.bpm})", True, color)

            y = 280 + i * 50
            self.screen.blit(song_text, (SCREEN_WIDTH//2 - song_text.get_width()//2, y))

        # คำแนะนำ
        inst = self.font.render("↑↓ to select, ENTER to play", True, GREEN)
        self.screen.blit(inst, (SCREEN_WIDTH//2 - inst.get_width()//2, 450))

    def draw_playing(self):
        """วาดหน้าเล่น"""
        # Hit zone
        pygame.draw.rect(self.screen, (50, 50, 50),
                        (0, HIT_ZONE_Y - 50, SCREEN_WIDTH, 100))
        pygame.draw.line(self.screen, YELLOW,
                        (0, HIT_ZONE_Y), (SCREEN_WIDTH, HIT_ZONE_Y), 3)

        # โน้ต
        lane_x = SCREEN_WIDTH // 2
        for note in self.notes:
            note.draw(self.screen, lane_x)

        # UI
        # Score
        score_text = self.font.render(f"Score: {self.score}", True, WHITE)
        self.screen.blit(score_text, (20, 20))

        # Combo
        if self.combo > 0:
            combo_text = self.big_font.render(f"x{self.combo}", True, YELLOW)
            self.screen.blit(combo_text, (SCREEN_WIDTH - combo_text.get_width() - 20, 20))

        # Stats
        stats_y = 80
        stats = [
            f"Perfect: {self.perfect}",
            f"Good: {self.good}",
            f"Miss: {self.miss}"
        ]
        for i, stat in enumerate(stats):
            text = self.font.render(stat, True, WHITE)
            self.screen.blit(text, (20, stats_y + i * 35))

    def draw_result(self):
        """วาดผลลัพธ์"""
        title = self.big_font.render("RESULTS", True, YELLOW)
        self.screen.blit(title, (SCREEN_WIDTH//2 - title.get_width()//2, 50))

        # Stats
        stats_y = 150
        stats = [
            f"Final Score: {self.score}",
            f"Max Combo: x{self.max_combo}",
            f"Perfect: {self.perfect}",
            f"Good: {self.good}",
            f"Miss: {self.miss}"
        ]

        for i, stat in enumerate(stats):
            text = self.font.render(stat, True, WHITE)
            self.screen.blit(text, (SCREEN_WIDTH//2 - text.get_width()//2, stats_y + i * 50))

        # Grade
        accuracy = (self.perfect + self.good) / max(1, self.perfect + self.good + self.miss)
        if accuracy >= 0.95:
            grade = "S"
        elif accuracy >= 0.9:
            grade = "A"
        elif accuracy >= 0.8:
            grade = "B"
        elif accuracy >= 0.7:
            grade = "C"
        else:
            grade = "D"

        grade_text = self.big_font.render(f"Grade: {grade}", True, YELLOW)
        self.screen.blit(grade_text, (SCREEN_WIDTH//2 - grade_text.get_width()//2, 450))

        # กลับเมนู
        back = self.font.render("Press ENTER to return", True, GREEN)
        self.screen.blit(back, (SCREEN_WIDTH//2 - back.get_width()//2, 550))


def main():
    print("💃 Dance Game - Pose Control")
    print("="*50)

    game = DanceGame()
    game.run()

    print("\n👋 Thanks for dancing!")


if __name__ == "__main__":
    main()
```

---

## 🎮 วิธีเล่น

```bash
python dance_game.py
```

### การเล่น

1. **เลือกเพลง** - ใช้ ↑↓ เลือก, ENTER เล่น
2. **ทำท่าตามโน้ต** - โน้ตตกลงมา ทำท่าตาม!
3. **Timing** - ทำท่าให้ตรงเวลา = คะแนนสูง
4. **Combo** - ตีต่อเนื่อง = Combo!

**ท่าต่างๆ:**
- 🕴️ Stand - ยืนปกติ
- 🙋‍♂️ Left Hand Up - ยกมือซ้าย
- 🙋 Right Hand Up - ยกมือขวา
- 🙌 Both Hands Up - ยกมือทั้งสองข้าง
- 🧎 Squat - นั่งยองๆ

---

## 🎯 Scoring

```
Perfect (< 20px): 100 points
Good (< 50px):     50 points
Miss:               0 points + Combo หาย

Grade:
S: 95%+
A: 90%+
B: 80%+
C: 70%+
D: <70%
```

---

## 💡 เคล็ดลับ

1. **Timing** - ฝึกจังหวะให้ดี
2. **ท่าชัดเจน** - ทำท่าให้ชัดเจน
3. **ไม่ตื่นเกิน** - ใจเย็นๆ
4. **ฝึก** - เริ่มจาก Easy
5. **สนุก** - เต้นให้มีความสุข! 💃

---

<div align="center">

**💃 Keep Dancing! 💃**

[⬅️ Workshop 8](../08_fruit_ninja/) | [➡️ Workshop 10](../10_basketball/) | [🏠 หน้าหลัก](../../README.md)

</div>

---

**Made with 💃 and 🎵 | 2025**
