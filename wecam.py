import cv2
import os
import uuid
import sys


def capture_feed(student_name):
    print(f"Starting image capture for {student_name}...")

    base_dir     = os.path.dirname(os.path.abspath(__file__))
    dataset_dir  = os.path.join(base_dir, 'data')
    haar_path    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(haar_path)

    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)

    student_training_dir   = os.path.join(dataset_dir, "training",   student_name)
    student_validation_dir = os.path.join(dataset_dir, "validation", student_name)

    os.makedirs(student_training_dir,   exist_ok=True)
    os.makedirs(student_validation_dir, exist_ok=True)

    video_capture  = cv2.VideoCapture(0)
    capture_limit  = 100          # images going to training
    captured_count = 0
    training_cap   = int(capture_limit * 1.6)  # 160 training, 40 validation → 200 total
    total_limit    = 200

    print("Press 'c' to capture an image. Press 'q' to quit.")

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame.")
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.imshow("Capture Images", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and len(faces) > 0:
            for (x, y, w, h) in faces:
                cropped_face = gray_frame[y:y + h, x:x + w]
                file_name    = f"face_{uuid.uuid4().hex}.jpg"

                if captured_count < training_cap:
                    save_path = os.path.join(student_training_dir, file_name)
                else:
                    save_path = os.path.join(student_validation_dir, file_name)

                cv2.imwrite(save_path, cropped_face)
                captured_count += 1
                print(f"Captured {captured_count}/{total_limit}")

            # ── BUG FIX: break the OUTER while loop once limit is reached ──
            if captured_count >= total_limit:
                print("Capture limit reached. Stopping.")
                break

        elif key == ord('q'):
            print("Exiting image capture...")
            break

    video_capture.release()
    cv2.destroyAllWindows()
    print(f"Images saved in {dataset_dir}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        capture_feed(sys.argv[1])
    else:
        print("Usage: python wecam.py <student_name>")