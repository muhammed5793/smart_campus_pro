import os
import cv2
import sqlite3

BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DB_PATH          = os.path.join(BASE_DIR, 'students.db')
MODEL_PATH       = os.path.join(BASE_DIR, 'model.h5')
TRAINING_FOLDER  = os.path.join(BASE_DIR, 'data', 'training')


def _load_model():
    """Load the Keras model lazily to avoid import-time crashes."""
    from tensorflow.keras.models import load_model
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    print("⚠ Model not found! Train the model first.")
    return None


def _get_class_labels(training_folder):
    """Return sorted class (folder) names from the training directory."""
    if not os.path.exists(training_folder):
        print(f"⚠ Training folder not found: {training_folder}")
        return []
    return sorted(
        f for f in os.listdir(training_folder)
        if os.path.isdir(os.path.join(training_folder, f))
    )


def detect_faces_and_notify():
    """Run face detection using the local webcam (OpenCV window)."""
    model        = _load_model()
    class_labels = _get_class_labels(TRAINING_FOLDER)

    conn   = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    video_capture = cv2.VideoCapture(0)
    face_cascade  = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = frame[y:y + h, x:x + w]
            face = cv2.resize(face, (150, 150)).reshape(1, 150, 150, 3) / 255.0

            if model is not None and class_labels:
                predictions     = model.predict(face, verbose=0)
                predicted_index = predictions.argmax()
                predicted_class = class_labels[predicted_index]
                confidence      = float(predictions.max())
            else:
                predicted_class = "Unknown"
                confidence      = 0.0

            if confidence < 0.6:
                predicted_class = "Stranger"
                label = f"Stranger - {confidence * 100:.2f}%"
                student_data = None
            else:
                cursor.execute(
                    "SELECT * FROM students WHERE name=? OR CAST(ad_no AS TEXT)=?",
                    (predicted_class, predicted_class)
                )
                student_data = cursor.fetchone()

                if student_data:
                    student_name = student_data[1]
                    label = f"{student_name} ({predicted_class}) - {confidence * 100:.2f}%"
                else:
                    label = f"Stranger ({predicted_class}) - {confidence * 100:.2f}%"

            print(f"Detected: {label}")

            # Draw bounding box and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Face Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    conn.close()
