"""
ตัวอย่างที่ 2: ตรวจจับแบบ Real-time จาก Webcam

เรียนรู้:
- เปิด webcam
- ตรวจจับวัตถุแบบ real-time
- แสดงผลลัพธ์แบบ live
- บันทึก video
"""

from ultralytics import YOLO
import cv2
import time

def main():
    print("📹 YOLO12 - Real-time Webcam Detection")
    print("=" * 50)
    print("\nการใช้งาน:")
    print("  - กด 'q' เพื่อออก")
    print("  - กด 's' เพื่อบันทึกภาพ")
    print("  - กด 'r' เพื่อเริ่ม/หยุดบันทึก video")

    # 1. โหลดโมเดล
    model = YOLO('yolo12n.pt')

    # 2. เปิด webcam
    cap = cv2.VideoCapture(0)

    # ตั้งค่า resolution (optional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ตัวแปรสำหรับบันทึก video
    recording = False
    video_writer = None

    # ตัวแปรสำหรับคำนวณ FPS
    fps = 0
    prev_time = time.time()

    print("\n✅ เปิด webcam สำเร็จ!")
    print("🎥 กำลังตรวจจับ...\n")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ ไม่สามารถอ่านภาพจาก webcam")
            break

        # ตรวจจับวัตถุ
        results = model(frame, verbose=False, conf=0.5)

        # วาดกรอบและ label
        annotated = results[0].plot()

        # คำนวณ FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        # แสดง FPS และจำนวนวัตถุ
        num_objects = len(results[0].boxes)
        cv2.putText(annotated, f'FPS: {fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f'Objects: {num_objects}', (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # แสดงสถานะบันทึก
        if recording:
            cv2.circle(annotated, (annotated.shape[1] - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(annotated, 'REC', (annotated.shape[1] - 80, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # แสดงผล
        cv2.imshow('YOLO12 Webcam Detection', annotated)

        # บันทึก video (ถ้าเปิด)
        if recording and video_writer is not None:
            video_writer.write(annotated)

        # จัดการ keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            # ออกจากโปรแกรม
            break

        elif key == ord('s'):
            # บันทึกภาพ
            filename = f'capture_{frame_count}.jpg'
            cv2.imwrite(filename, annotated)
            print(f"📸 บันทึกภาพ: {filename}")
            frame_count += 1

        elif key == ord('r'):
            # เริ่ม/หยุดบันทึก video
            if not recording:
                # เริ่มบันทึก
                filename = f'recording_{int(time.time())}.mp4'
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(
                    filename, fourcc, 20.0,
                    (annotated.shape[1], annotated.shape[0])
                )
                recording = True
                print(f"🎬 เริ่มบันทึก video: {filename}")
            else:
                # หยุดบันทึก
                recording = False
                video_writer.release()
                video_writer = None
                print("⏹️ หยุดบันทึก video")

    # ปิด webcam
    cap.release()
    if video_writer is not None:
        video_writer.release()
    cv2.destroyAllWindows()

    print("\n✅ ปิดโปรแกรมเรียบร้อย!")

if __name__ == "__main__":
    main()
