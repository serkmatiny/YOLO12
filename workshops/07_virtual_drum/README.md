# 🥁 Workshop 7: Virtual Drum - กลองเสมือนจริง

> **"ตีกลองโดยไม่ต้องมีกลอง แค่มีมือก็พอ!"** 🥁✨

---

## 🎯 วัตถุประสงค์

สร้างชุดกลองเสมือนจริงที่ตีด้วยมือในอากาศ!
- ✅ ตรวจจับมือทั้ง 2 ข้าง
- ✅ ตีกลอง 5 ตัว (Snare, Hi-hat, Cymbal, Tom, Bass)
- ✅ เสียงจริง!
- ✅ Visual feedback สวยงาม
- ✅ บันทึกเพลงได้!
- ✅ สนุกสุดๆ! 🎵

**Level:** ⭐⭐⭐⭐ Expert
**เวลา:** 2-3 ชั่วโมง
**ความสนุก:** ∞/10! 🌟

---

## 📦 สิ่งที่ต้องเตรียม

```bash
pip install ultralytics opencv-python pygame numpy
```

---

## 🎵 โครงสร้างเกม

```
📂 07_virtual_drum/
├── virtual_drum.py          # Main game
├── drum_detector.py         # Hand/drum detection
├── sounds/                  # Sound effects
│   ├── snare.wav
│   ├── hihat.wav
│   ├── cymbal.wav
│   ├── tom.wav
│   └── bass.wav
└── README.md
```

---

## 🚀 โค้ด

### Part 1: Drum Detector

```python
"""
drum_detector.py
ตรวจจับมือและการตีกลอง
"""

from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque

class DrumDetector:
    """ตรวจจับการตีกลอง"""

    def __init__(self, model_path='yolo12n-pose.pt'):
        self.model = YOLO(model_path)

        # Keypoints
        self.LEFT_WRIST = 9
        self.RIGHT_WRIST = 10
        self.LEFT_ELBOW = 7
        self.RIGHT_ELBOW = 8

        # Drum pads (x, y, width, height, name, color)
        self.drums = [
            {'x': 50, 'y': 200, 'w': 100, 'h': 100, 'name': 'Hi-hat', 'color': (255, 255, 0), 'key': 'h'},
            {'x': 200, 'y': 150, 'w': 120, 'h': 120, 'name': 'Snare', 'color': (255, 0, 0), 'key': 's'},
            {'x': 400, 'y': 100, 'w': 100, 'h': 100, 'name': 'Tom', 'color': (0, 255, 0), 'key': 't'},
            {'x': 550, 'y': 150, 'w': 100, 'h': 100, 'name': 'Cymbal', 'color': (255, 165, 0), 'key': 'c'},
            {'x': 250, 'y': 350, 'w': 140, 'h': 80, 'name': 'Bass', 'color': (0, 100, 255), 'key': 'b'},
        ]

        # Hit detection
        self.hit_threshold = 50  # pixels (ความเร็ว)
        self.last_positions = {'left': None, 'right': None}
        self.last_velocities = {'left': 0, 'right': 0}

        # History
        self.hit_cooldown = {}  # ป้องกันตีซ้ำเร็วเกิน
        self.cooldown_frames = 10

        print("✅ Drum Detector initialized")

    def detect(self, frame):
        """ตรวจจับมือและการตี"""
        results = self.model(frame, verbose=False)

        hands = {'left': None, 'right': None}
        hits = []

        if len(results) > 0 and results[0].keypoints is not None:
            kpts = results[0].keypoints.data[0].cpu().numpy()

            if len(kpts) > 0:
                # ดึงตำแหน่งมือ
                left_wrist = kpts[self.LEFT_WRIST][:2]
                right_wrist = kpts[self.RIGHT_WRIST][:2]

                # ตรวจสอบว่ามีจริง
                if left_wrist[0] > 0 and left_wrist[1] > 0:
                    hands['left'] = left_wrist

                if right_wrist[0] > 0 and right_wrist[1] > 0:
                    hands['right'] = right_wrist

                # คำนวณความเร็ว
                for hand_name, hand_pos in hands.items():
                    if hand_pos is not None and self.last_positions[hand_name] is not None:
                        # คำนวณความเร็ว (distance)
                        velocity = np.linalg.norm(hand_pos - self.last_positions[hand_name])
                        self.last_velocities[hand_name] = velocity

                        # ตรวจจับการตี (เคลื่อนที่เร็ว)
                        if velocity > self.hit_threshold:
                            # ตรวจสอบว่าตีกลองอันไหน
                            for i, drum in enumerate(self.drums):
                                if self.is_hit(hand_pos, drum):
                                    # ตรวจสอบ cooldown
                                    cooldown_key = f"{hand_name}_{i}"
                                    if cooldown_key not in self.hit_cooldown or self.hit_cooldown[cooldown_key] <= 0:
                                        hits.append({
                                            'drum_index': i,
                                            'drum_name': drum['name'],
                                            'hand': hand_name,
                                            'velocity': velocity
                                        })
                                        self.hit_cooldown[cooldown_key] = self.cooldown_frames

                    # อัพเดทตำแหน่ง
                    self.last_positions[hand_name] = hand_pos

        # ลด cooldown
        for key in list(self.hit_cooldown.keys()):
            self.hit_cooldown[key] -= 1
            if self.hit_cooldown[key] <= 0:
                del self.hit_cooldown[key]

        return hands, hits

    def is_hit(self, hand_pos, drum):
        """ตรวจสอบว่ามือตีกลองหรือไม่"""
        x, y = hand_pos
        return (drum['x'] <= x <= drum['x'] + drum['w'] and
                drum['y'] <= y <= drum['y'] + drum['h'])

    def visualize(self, frame, hands, recent_hits):
        """แสดงผล"""
        vis = frame.copy()
        h, w = frame.shape[:2]

        # วาดกลอง
        for i, drum in enumerate(self.drums):
            # ตรวจสอบว่าถูกตีหรือเปล่า
            is_hit = any(hit['drum_index'] == i for hit in recent_hits)

            color = drum['color']
            thickness = 5 if is_hit else 2

            # วาดกลอง
            cv2.rectangle(vis,
                         (drum['x'], drum['y']),
                         (drum['x'] + drum['w'], drum['y'] + drum['h']),
                         color, thickness)

            # ชื่อกลอง
            cv2.putText(vis, drum['name'],
                       (drum['x'] + 10, drum['y'] + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Effect เมื่อตี
            if is_hit:
                # วงกลมขยาย
                center = (drum['x'] + drum['w']//2, drum['y'] + drum['h']//2)
                cv2.circle(vis, center, 60, color, 3)

        # วาดมือ
        for hand_name, hand_pos in hands.items():
            if hand_pos is not None:
                x, y = int(hand_pos[0]), int(hand_pos[1])
                color = (0, 255, 0) if hand_name == 'left' else (255, 0, 0)

                # วาดมือ
                cv2.circle(vis, (x, y), 15, color, -1)

                # แสดงความเร็ว
                velocity = self.last_velocities[hand_name]
                cv2.putText(vis, f"{velocity:.0f}",
                           (x + 20, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # คำแนะนำ
        cv2.putText(vis, "Hit the drums with your hands!",
                   (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(vis, "Move hands FAST to hit harder!",
                   (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        return vis
```

---

### Part 2: Virtual Drum Game

```python
"""
virtual_drum.py
เกมกลองเสมือนจริง!
"""

import pygame
import cv2
import numpy as np
from drum_detector import DrumDetector
from collections import deque
import time
import os

# Initialize Pygame
pygame.init()
pygame.mixer.init()

# Constants
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)

class VirtualDrum:
    """กลองเสมือนจริง"""

    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Virtual Drum - Hand Control")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.big_font = pygame.font.Font(None, 72)

        self.detector = DrumDetector()
        self.cap = cv2.VideoCapture(0)

        # Load sounds
        self.sounds = self.load_sounds()

        # Recording
        self.recording = False
        self.recorded_hits = []
        self.recording_start_time = None

        # Recent hits (for visualization)
        self.recent_hits = deque(maxlen=5)
        self.hit_display_time = {}  # drum_index: timestamp

        # Stats
        self.total_hits = 0
        self.hits_per_drum = {i: 0 for i in range(len(self.detector.drums))}

        print("🎮 Virtual Drum initialized!")
        print("📸 Instructions:")
        print("   - Hit drums with your hands")
        print("   - Press R to start/stop recording")
        print("   - Press P to playback recording")
        print("   - Press S to show stats")
        print("   - Press Q to quit")

    def load_sounds(self):
        """โหลดเสียงกลอง"""
        sounds = {}
        sound_files = {
            0: 'hihat.wav',
            1: 'snare.wav',
            2: 'tom.wav',
            3: 'cymbal.wav',
            4: 'bass.wav'
        }

        sounds_dir = 'sounds'

        for i, filename in sound_files.items():
            path = os.path.join(sounds_dir, filename)
            if os.path.exists(path):
                sounds[i] = pygame.mixer.Sound(path)
            else:
                # ใช้เสียง beep ถ้าไม่มีไฟล์
                print(f"⚠️ ไม่พบ {path} - ใช้เสียง beep")
                sounds[i] = None

        return sounds

    def play_drum(self, drum_index, velocity):
        """เล่นเสียงกลอง"""
        if drum_index in self.sounds and self.sounds[drum_index] is not None:
            # ปรับ volume ตามความเร็ว
            volume = min(1.0, velocity / 100.0)
            self.sounds[drum_index].set_volume(volume)
            self.sounds[drum_index].play()
        else:
            # Beep สำรอง
            pygame.mixer.Sound.play(pygame.mixer.Sound(buffer=self.generate_beep(drum_index)))

    def generate_beep(self, drum_index):
        """สร้างเสียง beep (ถ้าไม่มีไฟล์เสียง)"""
        sample_rate = 22050
        duration = 0.1
        frequency = 200 + drum_index * 100

        n_samples = int(sample_rate * duration)
        buf = np.sin(2 * np.pi * frequency * np.linspace(0, duration, n_samples))
        buf = (buf * 32767).astype(np.int16)

        stereo = np.column_stack((buf, buf))
        return stereo.tobytes()

    def run(self):
        """รันเกม"""
        running = True

        while running:
            # Detect hands
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)

                hands, hits = self.detector.detect(frame)

                # Process hits
                current_time = time.time()
                for hit in hits:
                    self.play_drum(hit['drum_index'], hit['velocity'])
                    self.total_hits += 1
                    self.hits_per_drum[hit['drum_index']] += 1

                    # บันทึก
                    if self.recording:
                        record_time = current_time - self.recording_start_time
                        self.recorded_hits.append({
                            'time': record_time,
                            'drum': hit['drum_index'],
                            'velocity': hit['velocity']
                        })

                    # เพิ่มใน recent hits
                    self.recent_hits.append(hit)
                    self.hit_display_time[hit['drum_index']] = current_time

                # แสดง webcam
                vis_frame = self.detector.visualize(frame, hands, list(self.recent_hits))
                cv2.imshow('Drum Camera', vis_frame)

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False

                    if event.key == pygame.K_r:
                        # Toggle recording
                        if not self.recording:
                            self.start_recording()
                        else:
                            self.stop_recording()

                    if event.key == pygame.K_p:
                        # Playback
                        self.playback()

                    if event.key == pygame.K_s:
                        # Show stats
                        self.show_stats()

                    # Manual drum hit (keyboard backup)
                    drum_keys = {
                        pygame.K_h: 0,  # Hi-hat
                        pygame.K_s: 1,  # Snare
                        pygame.K_t: 2,  # Tom
                        pygame.K_c: 3,  # Cymbal
                        pygame.K_b: 4,  # Bass
                    }
                    if event.key in drum_keys:
                        self.play_drum(drum_keys[event.key], 80)

            # Draw
            self.draw()

            # FPS
            self.clock.tick(60)

            # OpenCV key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        pygame.quit()

    def draw(self):
        """วาดหน้าจอ"""
        self.screen.fill(BLACK)

        # Title
        title = self.big_font.render("🥁 VIRTUAL DRUM", True, WHITE)
        self.screen.blit(title, (SCREEN_WIDTH//2 - title.get_width()//2, 20))

        # Stats
        stats_y = 100
        stats = [
            f"Total Hits: {self.total_hits}",
            f"Recording: {'ON' if self.recording else 'OFF'}",
            f"Recorded: {len(self.recorded_hits)} hits"
        ]

        for i, text in enumerate(stats):
            color = RED if i == 1 and self.recording else WHITE
            stat_text = self.font.render(text, True, color)
            self.screen.blit(stat_text, (20, stats_y + i * 40))

        # Instructions
        instructions = [
            "Controls:",
            "R - Record",
            "P - Playback",
            "S - Stats",
            "H/S/T/C/B - Manual drums"
        ]

        inst_y = 300
        for i, text in enumerate(instructions):
            inst_text = self.font.render(text, True, GREEN)
            self.screen.blit(inst_text, (20, inst_y + i * 35))

        # Recent hits
        recent_y = 500
        recent_text = self.font.render("Recent hits:", True, WHITE)
        self.screen.blit(recent_text, (20, recent_y))

        for i, hit in enumerate(list(self.recent_hits)[-3:]):
            drum_name = self.detector.drums[hit['drum_index']]['name']
            hit_text = self.font.render(f"• {drum_name}", True, GREEN)
            self.screen.blit(hit_text, (40, recent_y + 40 + i * 30))

        pygame.display.flip()

    def start_recording(self):
        """เริ่มบันทึก"""
        self.recording = True
        self.recorded_hits = []
        self.recording_start_time = time.time()
        print("🔴 Recording started...")

    def stop_recording(self):
        """หยุดบันทึก"""
        self.recording = False
        print(f"⏹️ Recording stopped. Total: {len(self.recorded_hits)} hits")

    def playback(self):
        """เล่นซ้ำ"""
        if not self.recorded_hits:
            print("⚠️ No recording to playback!")
            return

        print(f"▶️ Playing back {len(self.recorded_hits)} hits...")

        start_time = time.time()
        for hit in self.recorded_hits:
            # รอจนถึงเวลาที่ถูกต้อง
            while time.time() - start_time < hit['time']:
                pygame.time.wait(1)

            # เล่นเสียง
            self.play_drum(hit['drum'], hit['velocity'])

        print("✅ Playback finished!")

    def show_stats(self):
        """แสดงสถิติ"""
        print("\n" + "="*50)
        print("📊 Drum Statistics")
        print("="*50)
        print(f"Total Hits: {self.total_hits}")
        print("\nHits per drum:")
        for i, drum in enumerate(self.detector.drums):
            count = self.hits_per_drum[i]
            percentage = (count / self.total_hits * 100) if self.total_hits > 0 else 0
            print(f"  {drum['name']:12} : {count:4} hits ({percentage:5.1f}%)")
        print("="*50 + "\n")


def main():
    print("🥁 Virtual Drum - Hand Control")
    print("="*50)

    game = VirtualDrum()
    game.run()

    print("\n👋 Thanks for drumming!")


if __name__ == "__main__":
    main()
```

---

## 🎵 การเพิ่มเสียง

### วิธีที่ 1: ดาวน์โหลดเสียงฟรี

```bash
# สร้างโฟลเดอร์
mkdir sounds

# ดาวน์โหลดจาก:
# https://freesound.org/
# หรือ https://www.zapsplat.com/

# วางไฟล์:
sounds/
├── hihat.wav
├── snare.wav
├── tom.wav
├── cymbal.wav
└── bass.wav
```

### วิธีที่ 2: สร้างเสียงเอง (Python)

```python
# generate_sounds.py
import numpy as np
from scipy.io import wavfile

def generate_drum_sound(frequency, duration, sample_rate=22050):
    """สร้างเสียงกลองง่ายๆ"""
    t = np.linspace(0, duration, int(sample_rate * duration))

    # Exponential decay
    decay = np.exp(-5 * t)

    # Sound wave
    wave = np.sin(2 * np.pi * frequency * t) * decay

    # Normalize
    wave = (wave * 32767).astype(np.int16)

    return wave

# สร้างเสียง
sounds = {
    'hihat.wav': (8000, 0.1),
    'snare.wav': (200, 0.2),
    'tom.wav': (150, 0.3),
    'cymbal.wav': (5000, 0.5),
    'bass.wav': (60, 0.4)
}

for filename, (freq, dur) in sounds.items():
    sound = generate_drum_sound(freq, dur)
    wavfile.write(f'sounds/{filename}', 22050, sound)

print("✅ Sounds generated!")
```

---

## 🎮 วิธีเล่น

### 1. เตรียม

```bash
# สร้างโฟลเดอร์เสียง
mkdir sounds

# ใส่ไฟล์เสียง หรือ generate
python generate_sounds.py

# รันเกม
python virtual_drum.py
```

### 2. การเล่น

**มือ:**
- 🥁 **วงมือเร็วๆ** เข้าหากลอง = ตี!
- 💥 **ยิ่งเร็ว ยิ่งดัง!**
- 🎵 ตีกลองต่างๆ สร้างจังหวะ

**คีย์บอร์ด (สำรอง):**
- `H` - Hi-hat
- `S` - Snare
- `T` - Tom
- `C` - Cymbal
- `B` - Bass
- `R` - บันทึก
- `P` - เล่นซ้ำ
- `Q` - ออก

---

## 🎯 Features

✅ **5 กลอง** - Hi-hat, Snare, Tom, Cymbal, Bass
✅ **Hand Detection** - ตีด้วยมือจริง!
✅ **Dynamic Volume** - ตีเร็ว = ดังขึ้น
✅ **Recording** - บันทึกและเล่นซ้ำ
✅ **Statistics** - ดูสถิติการตี
✅ **Visual Feedback** - Effect สวยงาม

---

## 💡 เคล็ดลับ

1. **จังหวะ** - ฝึกเคาะจังหวะให้ชัดเจน
2. **ความเร็ว** - วงมือเร็วๆ เพื่อความดังชัดเจน
3. **ระยะ** - อยู่ห่างกล้อง ~1.5 เมตร
4. **แสง** - ห้องสว่างพอดี
5. **ฝึกซ้อม** - ฝึกบ่อยๆ จะเก่งขึ้น! 🎵

**มุกตลก:**
> "ตีกลองเสมือน = ออกกำลังกาย + เล่นดนตรี
> เพื่อนบ้านไม่รบกวน! 😂🥁"

---

## 🚀 ขยายความสามารถ

**Ideas:**
1. **More Drums** - เพิ่มกลองตัวอื่นๆ
2. **Songs to Play** - เพลงให้เล่นตาม
3. **Scoring System** - ให้คะแนนความแม่นยำ
4. **Multiplayer** - 2 คนเล่นพร้อมกัน
5. **Different Kits** - ชุดกลองหลายแบบ (Rock, Jazz, Electronic)
6. **Export MIDI** - ส่งออกเป็น MIDI file

---

<div align="center">

**🥁 Enjoy Drumming! 🥁**

**"Make music with your hands!"**

[⬅️ Workshop 6](../06_snake_game/) | [➡️ Workshop 8](../08_fruit_ninja/) | [🏠 หน้าหลัก](../../README.md)

</div>

---

**Made with 🥁 and 🎵 | 2025**
