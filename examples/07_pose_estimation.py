"""
ตัวอย่างที่ 7: Pose Estimation - ตรวจจับท่าทาง

เรียนรู้:
- Pose estimation ด้วย YOLO12
- วิเคราะห์ท่าทาง
- นับการออกกำลังกาย
- ตรวจจับท่าทางผิดปกติ
"""

from ultralytics import YOLO
import cv2
import numpy as np
import math

class PoseAnalyzer:
    """วิเคราะห์ท่าทาง"""

    def __init__(self, model_path='yolo12n-pose.pt'):
        self.model = YOLO(model_path)

        # Keypoints (17 points for COCO pose)
        self.keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]

        # Skeleton connections
        self.skeleton = [
            (0, 1), (0, 2), (1, 3), (2, 4),  # หัว
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # แขน
            (5, 11), (6, 12), (11, 12),  # ลำตัว
            (11, 13), (13, 15), (12, 14), (14, 16)  # ขา
        ]

    def detect_pose(self, image):
        """ตรวจจับท่าทาง"""
        results = self.model(image, verbose=False)
        return results[0]

    def calculate_angle(self, a, b, c):
        """คำนวณมุมระหว่าง 3 จุด"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
                  np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = np.abs(radians * 180.0 / np.pi)

        if angle > 180.0:
            angle = 360 - angle

        return angle

    def check_pushup_pose(self, keypoints):
        """เช็คว่าอยู่ในท่า push-up หรือไม่"""
        if len(keypoints) < 17:
            return None, None

        # ดึง keypoints สำคัญ
        left_shoulder = keypoints[5][:2]
        right_shoulder = keypoints[6][:2]
        left_elbow = keypoints[7][:2]
        right_elbow = keypoints[8][:2]
        left_wrist = keypoints[9][:2]
        right_wrist = keypoints[10][:2]

        # คำนวณมุมแขน
        left_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)

        avg_angle = (left_angle + right_angle) / 2

        # กำหนดสถานะ
        if avg_angle > 160:
            return 'up', avg_angle
        elif avg_angle < 90:
            return 'down', avg_angle
        else:
            return 'middle', avg_angle

    def count_pushups(self, video_path, output_path=None):
        """นับจำนวน push-ups"""
        print(f"💪 นับ Push-ups จาก: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ ไม่สามารถเปิดวิดีโอได้")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # ตัวแปรนับ
        count = 0
        state = None  # 'up' or 'down'

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ตรวจจับ pose
            results = self.detect_pose(frame)

            if results.keypoints is not None and len(results.keypoints) > 0:
                keypoints = results.keypoints.xy[0].cpu().numpy()

                # เช็คท่า push-up
                pose_state, angle = self.check_pushup_pose(keypoints)

                # นับ
                if pose_state == 'down' and state != 'down':
                    state = 'down'
                elif pose_state == 'up' and state == 'down':
                    count += 1
                    state = 'up'

                # วาด skeleton
                self._draw_skeleton(frame, keypoints)

                # แสดงข้อมูล
                if angle:
                    cv2.putText(frame, f'Angle: {angle:.0f}', (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # แสดงจำนวน
            cv2.putText(frame, f'Push-ups: {count}', (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

            if writer:
                writer.write(frame)

            cv2.imshow('Push-up Counter', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print(f"✅ นับได้ทั้งหมด: {count} ครั้ง")
        return count

    def _draw_skeleton(self, frame, keypoints):
        """วาด skeleton"""
        # วาดเส้นเชื่อม
        for connection in self.skeleton:
            pt1_idx, pt2_idx = connection
            if pt1_idx < len(keypoints) and pt2_idx < len(keypoints):
                pt1 = tuple(map(int, keypoints[pt1_idx]))
                pt2 = tuple(map(int, keypoints[pt2_idx]))

                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                    cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

        # วาด keypoints
        for i, kpt in enumerate(keypoints):
            x, y = map(int, kpt[:2])
            if x > 0 and y > 0:
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

    def analyze_yoga_pose(self, image):
        """วิเคราะห์ท่าโยคะ"""
        results = self.detect_pose(image)

        if results.keypoints is None or len(results.keypoints) == 0:
            return None

        keypoints = results.keypoints.xy[0].cpu().numpy()

        # วิเคราะห์ท่าต่างๆ
        poses = {
            'Tree Pose': self._check_tree_pose(keypoints),
            'Warrior Pose': self._check_warrior_pose(keypoints),
            'Downward Dog': self._check_downward_dog(keypoints),
        }

        return poses

    def _check_tree_pose(self, keypoints):
        """เช็คท่า Tree Pose"""
        # ตรวจสอบความสมดุล (ยืนขาเดียว)
        left_ankle = keypoints[15]
        right_ankle = keypoints[16]
        left_knee = keypoints[13]
        right_knee = keypoints[14]

        # คำนวณระยะห่างของเข่า
        knee_distance = np.linalg.norm(left_knee - right_knee)

        if knee_distance > 50:  # threshold
            return True, "Tree Pose detected"
        return False, "Not Tree Pose"

    def _check_warrior_pose(self, keypoints):
        """เช็คท่า Warrior Pose"""
        # ตรวจสอบท่าขาแยก แขนยกขึ้น
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        left_wrist = keypoints[9]
        right_wrist = keypoints[10]

        # เช็คแขนยกขึ้น
        arms_up = (left_wrist[1] < left_shoulder[1]) and \
                  (right_wrist[1] < right_shoulder[1])

        if arms_up:
            return True, "Warrior Pose detected"
        return False, "Not Warrior Pose"

    def _check_downward_dog(self, keypoints):
        """เช็คท่า Downward Dog"""
        # ตรวจสอบท่าตัว V คว่ำ
        nose = keypoints[0]
        left_wrist = keypoints[9]
        right_wrist = keypoints[10]
        left_ankle = keypoints[15]
        right_ankle = keypoints[16]

        # เช็คว่าหัวต่ำกว่าข้อมือและข้อเท้า
        head_low = nose[1] > left_wrist[1] and nose[1] > right_wrist[1]

        if head_low:
            return True, "Downward Dog detected"
        return False, "Not Downward Dog"


def main():
    print("🧘 YOLO12 - Pose Estimation")
    print("=" * 60)

    analyzer = PoseAnalyzer()

    # ตัวอย่าง 1: นับ Push-ups
    print("\n=== ตัวอย่างที่ 1: นับ Push-ups ===")
    # analyzer.count_pushups('pushup_video.mp4', 'output_pushups.mp4')

    # ตัวอย่าง 2: วิเคราะห์ท่าโยคะ
    print("\n=== ตัวอย่างที่ 2: วิเคราะห์ท่าโยคะ ===")
    # poses = analyzer.analyze_yoga_pose('yoga_image.jpg')
    # if poses:
    #     for pose_name, (detected, msg) in poses.items():
    #         print(f"   {pose_name}: {msg}")

    # ตัวอย่าง 3: Real-time pose detection
    print("\n=== ตัวอย่างที่ 3: Real-time Webcam ===")
    print("กด 'q' เพื่อออก")

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = analyzer.detect_pose(frame)

        if results.keypoints is not None and len(results.keypoints) > 0:
            keypoints = results.keypoints.xy[0].cpu().numpy()
            analyzer._draw_skeleton(frame, keypoints)

            # เช็คท่า push-up
            pose_state, angle = analyzer.check_pushup_pose(keypoints)
            if pose_state and angle:
                cv2.putText(frame, f'State: {pose_state} | Angle: {angle:.0f}',
                           (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Pose Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n✅ เสร็จสิ้น!")


if __name__ == "__main__":
    main()
