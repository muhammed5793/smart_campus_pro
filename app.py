import os
import io
import json
import sqlite3
import subprocess
import threading
import time
import numpy as np
from flask import Flask, render_template, request, redirect, jsonify, Response
import cv2

# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DB_PATH    = os.path.join(BASE_DIR, 'students.db')
MODEL_PATH = os.path.join(BASE_DIR, 'model.h5')
DATA_DIR   = os.path.join(BASE_DIR, 'data')

# ── Lazy imports for heavy deps ────────────────────────────────────────
def _get_train():
    from train import train_ai
    return train_ai

# ── Keras model (loaded once on first detection request) ──────────────
_keras_model     = None
_class_labels    = None
_face_cascade    = None

# ── DroidCam streaming state ───────────────────────────────
_droidcam_active  = False
_droidcam_frame   = None   # latest raw JPEG bytes (with detection overlay)
_droidcam_lock    = threading.Lock()
_latest_detection = {'detected': False, 'student': None, 'confidence': 0}

def _load_detection_assets():
    global _keras_model, _class_labels, _face_cascade
    if _keras_model is None and os.path.exists(MODEL_PATH):
        from tensorflow.keras.models import load_model
        _keras_model = load_model(MODEL_PATH)

    training_dir = os.path.join(DATA_DIR, 'training')
    if _class_labels is None and os.path.exists(training_dir):
        _class_labels = sorted(
            f for f in os.listdir(training_dir)
            if os.path.isdir(os.path.join(training_dir, f))
        )

    if _face_cascade is None:
        _face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

# ── DB ─────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    # Create table with all columns
    cur.execute('''
        CREATE TABLE IF NOT EXISTS students (
            ad_no      TEXT PRIMARY KEY,
            name       TEXT NOT NULL,
            mark       REAL,
            attendance REAL,
            department TEXT,
            course     TEXT,
            semester   TEXT,
            contact    TEXT,
            email      TEXT,
            skills     TEXT
        )
    ''')
    # Migrate: add any missing columns to an older DB
    existing = {row[1] for row in cur.execute("PRAGMA table_info(students)")}
    for col, typedef in [
        ('course',    'TEXT'),
        ('semester',  'TEXT'),
        ('contact',   'TEXT'),
        ('email',     'TEXT'),
        ('skills',    'TEXT'),
    ]:
        if col not in existing:
            cur.execute(f'ALTER TABLE students ADD COLUMN {col} {typedef}')
    conn.commit()
    conn.close()

init_db()

app = Flask(__name__)

# ── Globals ────────────────────────────────────────────────────────────
student_name = ""

# ── Helpers ────────────────────────────────────────────────────────────
def get_all_students():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute('SELECT * FROM students')
    rows = cur.fetchall()
    conn.close()
    return rows

def get_student_dict(row):
    """Map a DB row tuple to a dict."""
    keys = ['ad_no','name','mark','attendance','department','course','semester','contact','email','skills']
    return dict(zip(keys, row + (None,) * (len(keys) - len(row))))

# ── Routes ─────────────────────────────────────────────────────────────

@app.route('/')
def home():
    students = get_all_students()
    return render_template('index.html', students=students)


@app.route('/add_student', methods=['POST'])
def add_student():
    f = request.form
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    try:
        cur.execute('''
            INSERT OR REPLACE INTO students
              (ad_no, name, mark, attendance, department, course, semester, contact, email, skills)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        ''', (
            f.get('ad_no','').strip(),
            f.get('name','').strip(),
            f.get('marks') or None,
            f.get('attendance') or None,
            f.get('department','').strip() or None,
            f.get('course','').strip() or None,
            f.get('semester','').strip() or None,
            f.get('contact','').strip() or None,
            f.get('email','').strip() or None,
            f.get('skills','').strip() or None,
        ))
        conn.commit()
    finally:
        conn.close()
    return redirect('/')


@app.route('/delete_student/<ad_no>', methods=['DELETE'])
def delete_student(ad_no):
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute('DELETE FROM students WHERE ad_no=?', (ad_no,))
    conn.commit()
    conn.close()
    return jsonify({'message': 'Student deleted successfully!'})


@app.route('/set_student_name', methods=['POST'])
def set_student_name():
    global student_name
    student_name = request.form.get('name', '').strip()
    if not student_name:
        return 'Student name is required!', 400
    return 'OK'


# ── Browser-based photo capture ──────────────────────────────────────
@app.route('/save_photo', methods=['POST'])
def save_photo():
    global student_name
    if not student_name:
        return jsonify({'error': 'No student name set'}), 400

    photo_file = request.files.get('photo')
    count      = int(request.form.get('count', 0))
    if not photo_file:
        return jsonify({'error': 'No photo'}), 400

    # Decide training vs validation (80/20 split of 200 total)
    if count < 160:
        folder = os.path.join(DATA_DIR, 'training', student_name)
    else:
        folder = os.path.join(DATA_DIR, 'validation', student_name)
    os.makedirs(folder, exist_ok=True)

    img_bytes = photo_file.read()
    nparr     = np.frombuffer(img_bytes, np.uint8)
    frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({'error': 'Invalid image'}), 400

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    saved = 0
    for (x, y, w, h) in faces:
        face_img  = gray[y:y+h, x:x+w]
        file_path = os.path.join(folder, f'face_{count}_{saved}.jpg')
        cv2.imwrite(file_path, face_img)
        saved += 1

    if saved == 0:
        # Save the full frame if no face detected (user can retake)
        cv2.imwrite(os.path.join(folder, f'frame_{count}.jpg'), gray)

    return jsonify({'saved': saved, 'count': count})


# ── Live frame detection ──────────────────────────────────────────────
@app.route('/detect_frame', methods=['POST'])
def detect_frame():
    frame_file = request.files.get('frame')
    if not frame_file:
        return jsonify({'detected': False}), 400

    _load_detection_assets()

    img_bytes = frame_file.read()
    nparr     = np.frombuffer(img_bytes, np.uint8)
    frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'detected': False}), 400

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) == 0 or _keras_model is None or not _class_labels:
        return jsonify({'detected': False})

    x, y, w, h   = faces[0]
    face          = frame[y:y+h, x:x+w]
    face_rgb      = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face_resized  = cv2.resize(face_rgb, (150, 150)).reshape(1, 150, 150, 3) / 255.0

    predictions   = _keras_model.predict(face_resized, verbose=0)
    pred_index    = int(predictions.argmax())
    confidence    = float(predictions.max())

    if confidence < 0.6:
        return jsonify({'detected': True, 'student': None, 'confidence': confidence})

    predicted_class = _class_labels[pred_index]

    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute('SELECT * FROM students WHERE ad_no=? OR name=?', (predicted_class, predicted_class))
    row = cur.fetchone()
    conn.close()

    if not row:
        return jsonify({'detected': True, 'student': None, 'confidence': confidence})

    student = get_student_dict(row)
    return jsonify({'detected': True, 'student': student, 'confidence': confidence})


# ── Train ──────────────────────────────────────────────────────────────
@app.route('/train_model')
def train_model():
    train_ai = _get_train()
    train_ai()
    return 'OK'


# ── DroidCam background capture thread ────────────────────────────────
def _droidcam_worker(droidcam_url):
    """
    Reads frames from DroidCam MJPEG stream, runs face detection + ML,
    draws bounding boxes, stores the JPEG bytes and latest detection result.
    """
    global _droidcam_active, _droidcam_frame, _latest_detection

    _load_detection_assets()

    cap = cv2.VideoCapture(droidcam_url)
    if not cap.isOpened():
        print(f"[DroidCam] Cannot open stream: {droidcam_url}")
        _droidcam_active = False
        return

    conn   = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    print(f"[DroidCam] Stream opened: {droidcam_url}")

    while _droidcam_active:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        detection_result = {'detected': False, 'student': None, 'confidence': 0}

        if _face_cascade is not None:
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            for (x, y, w, h) in faces:
                detection_result['detected'] = True

                if _keras_model is not None and _class_labels:
                    face_img     = frame[y:y+h, x:x+w]
                    face_rgb     = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, (150, 150)).reshape(1, 150, 150, 3) / 255.0
                    preds        = _keras_model.predict(face_resized, verbose=0)
                    pred_idx     = int(preds.argmax())
                    confidence   = float(preds.max())
                    pred_class   = _class_labels[pred_idx]
                else:
                    confidence, pred_class = 0.0, 'Unknown'

                if confidence >= 0.6:
                    cursor.execute(
                        'SELECT * FROM students WHERE ad_no=? OR name=?',
                        (pred_class, pred_class)
                    )
                    row = cursor.fetchone()
                    if row:
                        student = get_student_dict(row)
                        detection_result['student']    = student
                        detection_result['confidence'] = confidence
                        label = f"{student['name']} - {confidence*100:.1f}%"
                        color = (0, 255, 120)
                    else:
                        label = f"Stranger - {confidence*100:.1f}%"
                        color = (0, 140, 255)
                else:
                    label = f"Stranger - {confidence*100:.1f}%"
                    color = (0, 140, 255)

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        # Encode frame as JPEG
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with _droidcam_lock:
            _droidcam_frame   = buf.tobytes()
            _latest_detection = detection_result

    cap.release()
    conn.close()
    print("[DroidCam] Stream closed.")


# ── DroidCam Routes ────────────────────────────────────────────────────

@app.route('/start_droidcam', methods=['POST'])
def start_droidcam():
    global _droidcam_active
    data = request.get_json(force=True)
    ip   = (data or {}).get('ip', '').strip()
    if not ip:
        return jsonify({'error': 'IP address is required'}), 400

    droidcam_url = f'http://{ip}:4747/video'

    if _droidcam_active:
        # Already running — stop first
        _droidcam_active = False
        time.sleep(0.3)

    _droidcam_active = True
    t = threading.Thread(target=_droidcam_worker, args=(droidcam_url,), daemon=True)
    t.start()
    return jsonify({'ok': True, 'url': droidcam_url})


@app.route('/stop_droidcam', methods=['POST'])
def stop_droidcam():
    global _droidcam_active
    _droidcam_active = False
    return jsonify({'ok': True})


@app.route('/droidcam_feed')
def droidcam_feed():
    """Multipart MJPEG stream served to the browser <img> tag."""
    def generate():
        while _droidcam_active:
            with _droidcam_lock:
                frame = _droidcam_frame
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.04)   # ~25 fps cap

    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/latest_detection')
def latest_detection():
    """Returns the most recent face detection result as JSON."""
    with _droidcam_lock:
        result = dict(_latest_detection)
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True, threaded=True)
