from flask import Flask, render_template, request, send_file, abort
import os
import csv
import json
import numpy as np
import sqlite3
from datetime import datetime, timedelta
import os as env_os

try:
    from pymongo import MongoClient
except ModuleNotFoundError:
    MongoClient = None

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
    print("OpenCV is not installed. Install opencv-contrib-python to run this app.")

app = Flask(__name__)

# ================= MONGODB ATLAS CONFIG ================= #
# Set MONGO_URI environment variable to enable MongoDB Atlas
MONGO_URI = env_os.getenv("MONGO_URI", "").strip()

try:
    if MongoClient is None or not MONGO_URI:
        raise RuntimeError("MongoDB not configured")

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    client.admin.command("ping")
    db = client["attendance"]
    students_collection = db["students"]
    attendance_collection = db["attendance"]
    USE_MONGODB = True
    print("Connected to MongoDB")
except Exception:
    print("MongoDB not available, using CSV fallback")
    USE_MONGODB = False
    db = None
    students_collection = None
    attendance_collection = None

# ================= FOLDERS ================= #
DATASET_PATH = "dataset"
ATTENDANCE_DIR = "attendance"
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.csv")
MODEL_DIR = "models"
EMBEDDINGS_DB = "face_embeddings.db"
FACE_DETECTOR_MODEL = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
FACE_RECOGNIZER_MODEL = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
FACE_MATCH_THRESHOLD = 0.363

for folder in (DATASET_PATH, ATTENDANCE_DIR, MODEL_DIR):
    if not os.path.exists(folder):
        os.makedirs(folder)

CASCADE_FILE = "haar cascade_frontalface_default.xml"
BUILTIN_CASCADE = (
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if cv2 is not None
    else None
)

# ================= HELPERS ================= #

def get_face_detector():
    """Load face cascade classifier with error handling"""
    if cv2 is None or BUILTIN_CASCADE is None:
        return None

    try:
        detector = cv2.CascadeClassifier(BUILTIN_CASCADE)
        if detector.empty():
            raise ValueError("Built-in cascade is empty")
        return detector
    except Exception as e:
        print(f"Warning: Could not load cascade: {e}")
        return None


def get_embedding_connection():
    conn = sqlite3.connect(EMBEDDINGS_DB)
    conn.row_factory = sqlite3.Row
    return conn


def init_embedding_db():
    with get_embedding_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_embeddings (
                student_id TEXT PRIMARY KEY,
                student_name TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                sample_count INTEGER NOT NULL DEFAULT 0,
                sample_image_path TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )


def count_registered_students():
    with get_embedding_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS total FROM student_embeddings").fetchone()
        return int(row["total"]) if row else 0


def load_student_profiles():
    with get_embedding_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                student_id,
                student_name,
                sample_count,
                sample_image_path,
                created_at,
                updated_at
            FROM student_embeddings
            ORDER BY updated_at DESC, student_name ASC
            """
        ).fetchall()

    profiles = []
    for row in rows:
        profiles.append(
            {
                "student_id": row["student_id"],
                "student_name": row["student_name"],
                "sample_count": int(row["sample_count"] or 0),
                "sample_image_path": row["sample_image_path"],
                "created_at": row["created_at"] or "",
                "updated_at": row["updated_at"] or "",
            }
        )
    return profiles


def student_exists(student_id):
    with get_embedding_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM student_embeddings WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        return row is not None


def save_student_embedding(student_id, student_name, embedding, sample_count, sample_image_path):
    payload = json.dumps([float(value) for value in embedding])
    now = datetime.now().isoformat()
    with get_embedding_connection() as conn:
        conn.execute(
            """
            INSERT INTO student_embeddings (
                student_id, student_name, embedding_json, sample_count,
                sample_image_path, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                student_name = excluded.student_name,
                embedding_json = excluded.embedding_json,
                sample_count = excluded.sample_count,
                sample_image_path = excluded.sample_image_path,
                updated_at = excluded.updated_at
            """,
            (
                student_id,
                student_name,
                payload,
                sample_count,
                sample_image_path,
                now,
                now,
            ),
        )


def load_student_embeddings():
    with get_embedding_connection() as conn:
        rows = conn.execute(
            """
            SELECT student_id, student_name, embedding_json, sample_count, sample_image_path
            FROM student_embeddings
            ORDER BY student_name
            """
        ).fetchall()

    students = []
    for row in rows:
        students.append(
            {
                "student_id": row["student_id"],
                "student_name": row["student_name"],
                "embedding": np.array(json.loads(row["embedding_json"]), dtype=np.float32),
                "sample_count": row["sample_count"],
                "sample_image_path": row["sample_image_path"],
            }
        )
    return students


def get_face_models():
    if cv2 is None:
        return None, None

    if not os.path.isfile(FACE_DETECTOR_MODEL) or not os.path.isfile(FACE_RECOGNIZER_MODEL):
        return None, None

    try:
        detector = cv2.FaceDetectorYN.create(
            FACE_DETECTOR_MODEL,
            "",
            (320, 320),
            0.9,
            0.3,
            5000,
        )
        recognizer = cv2.FaceRecognizerSF.create(FACE_RECOGNIZER_MODEL, "")
        return detector, recognizer
    except Exception as error:
        print(f"Face model load error: {error}")
        return None, None


def detect_faces_bgr(image, detector):
    if image is None or detector is None:
        return np.empty((0, 15), dtype=np.float32)

    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def get_primary_face(faces):
    if faces is None or len(faces) == 0:
        return None
    return max(faces, key=lambda face: float(face[2] * face[3]))


def face_box_to_rect(face):
    x, y, w, h = [int(value) for value in face[:4]]
    return x, y, w, h


def extract_face_embedding(image, detector, recognizer, face=None):
    if detector is None or recognizer is None:
        return None, None

    faces = detect_faces_bgr(image, detector)
    if len(faces) == 0:
        return None, None

    selected_face = get_primary_face(faces) if face is None else face
    aligned_face = recognizer.alignCrop(image, selected_face)
    feature = recognizer.feature(aligned_face)
    return feature.flatten().astype(np.float32), selected_face


def cosine_similarity(embedding_a, embedding_b):
    denominator = float(np.linalg.norm(embedding_a) * np.linalg.norm(embedding_b))
    if denominator == 0:
        return 0.0
    return float(np.dot(embedding_a, embedding_b) / denominator)


def match_student_embedding(candidate_embedding, students):
    best_match = None
    best_score = -1.0

    for student in students:
        score = cosine_similarity(candidate_embedding, student["embedding"])
        if score > best_score:
            best_score = score
            best_match = student

    if best_match is None or best_score < FACE_MATCH_THRESHOLD:
        return None, best_score

    return best_match, best_score


def prepare_window(window_name, width=960, height=720):
    if cv2 is None:
        return

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(window_name, width, height)
    except Exception:
        pass

    if hasattr(cv2, "WND_PROP_TOPMOST"):
        try:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass


def open_camera(camera_source="webcam", camera_url=""):
    """Open the default webcam or a phone/IP camera stream."""
    if cv2 is None:
        return None

    if camera_source == "phone":
        stream_url = (camera_url or "").strip()
        if not stream_url:
            return None

        cam = cv2.VideoCapture(stream_url)
        if cam is not None and cam.isOpened():
            return cam
        if cam is not None:
            cam.release()
        return None

    backends = [None]
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(cv2.CAP_DSHOW)
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(cv2.CAP_MSMF)

    for backend in backends:
        cam = cv2.VideoCapture(0) if backend is None else cv2.VideoCapture(0, backend)
        if cam is not None and cam.isOpened():
            return cam
        if cam is not None:
            cam.release()

    return None


def extract_face(gray_image, detector):
    """Extract the first face from an image using cascade classifier"""
    if detector is None or detector.empty():
        return None
    
    try:
        faces = detector.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
    except Exception as e:
        print(f"Detection error: {e}")
        return None
    
    if len(faces) == 0:
        return None
    
    x, y, w, h = faces[0]
    return gray_image[y:y+h, x:x+w], (x, y, w, h)


def prepare_training_data():
    faces = []
    labels = []
    label_names = {}
    detector = get_face_detector()
    current_label = 0

    for folder_name in sorted(os.listdir(DATASET_PATH)):
        folder_path = os.path.join(DATASET_PATH, folder_name)
        if not os.path.isdir(folder_path):
            continue

        label_names[current_label] = folder_name
        for image_name in sorted(os.listdir(folder_path)):
            image_path = os.path.join(folder_path, image_name)
            image = cv2.imread(image_path)
            if image is None:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            result = extract_face(gray, detector)
            if result is None:
                continue
            face_image, _ = result
            faces.append(face_image)
            labels.append(current_label)

        current_label += 1

    return faces, labels, label_names


def train_recognizer():
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is not installed. Please install opencv-contrib-python."
        )

    faces, labels, label_names = prepare_training_data()
    if len(faces) == 0:
        return None, label_names

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV face module is required. Install opencv-contrib-python."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    return recognizer, label_names


def save_attendance_csv(student_id, student_name, status="Present"):
    file_exists = os.path.isfile(ATTENDANCE_FILE)
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Student ID", "Name", "Date", "Time", "Status"])
        writer.writerow([student_id, student_name, date, time, status])


def save_attendance_mongodb(student_id, student_name, status="Present"):
    if not USE_MONGODB or attendance_collection is None:
        return save_attendance_csv(student_id, student_name, status)

    now = datetime.now()
    attendance_collection.insert_one({
        "student_id": student_id,
        "student_name": student_name,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "status": status,
        "timestamp": now
    })

    if status == "Present" and students_collection is not None:
        students_collection.update_one(
            {"student_id": student_id},
            {
                "$set": {"student_name": student_name, "last_seen_at": now},
                "$inc": {"days_present": 1}
            },
            upsert=True
        )
    elif status == "Absent" and students_collection is not None:
        students_collection.update_one(
            {"student_id": student_id},
            {
                "$set": {"student_name": student_name},
                "$inc": {"days_absent": 1}
            },
            upsert=True
        )


def save_attendance(student_id, student_name, status="Present"):
    """Save attendance to MongoDB if available, otherwise to CSV"""
    if USE_MONGODB:
        save_attendance_mongodb(student_id, student_name, status)
    else:
        save_attendance_csv(student_id, student_name, status)


def normalize_attendance_record(record):
    """Unify MongoDB and CSV attendance records for template rendering."""
    return {
        "student_id": record.get("student_id") or record.get("Student ID") or "",
        "student_name": record.get("student_name") or record.get("Name") or "",
        "date": record.get("date") or record.get("Date") or "",
        "time": record.get("time") or record.get("Time") or "",
        "status": record.get("status") or record.get("Status") or "",
    }


def fetch_attendance_records():
    records = []

    if USE_MONGODB and attendance_collection:
        records = list(attendance_collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(300))
    elif os.path.isfile(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, newline="") as f:
            reader = csv.DictReader(f)
            records = list(reader)

    records = [normalize_attendance_record(record) for record in records]
    records.sort(key=lambda record: f"{record['date']} {record['time']}", reverse=True)
    return records


def build_student_dashboard(profiles, records):
    today = datetime.now().strftime("%Y-%m-%d")
    stats_by_student = {}

    for record in records:
        student_id = record["student_id"]
        if not student_id:
            continue

        student_stats = stats_by_student.setdefault(
            student_id,
            {
                "present_count": 0,
                "absent_count": 0,
                "last_seen": "",
                "last_status": "No Record",
                "today_status": "Not Marked",
            },
        )

        if record["status"] == "Present":
            student_stats["present_count"] += 1
        elif record["status"] == "Absent":
            student_stats["absent_count"] += 1

        timestamp = f"{record['date']} {record['time']}".strip()
        if timestamp and timestamp > student_stats["last_seen"]:
            student_stats["last_seen"] = timestamp
            student_stats["last_status"] = record["status"] or "Unknown"

        if record["date"] == today and student_stats["today_status"] == "Not Marked":
            student_stats["today_status"] = record["status"] or "Unknown"

    students = []
    for profile in profiles:
        stats = stats_by_student.get(
            profile["student_id"],
            {
                "present_count": 0,
                "absent_count": 0,
                "last_seen": "",
                "last_status": "No Record",
                "today_status": "Not Marked",
            },
        )
        students.append(
            {
                **profile,
                **stats,
                "photo_url": f"/student-photo/{profile['student_id']}" if profile.get("sample_image_path") else "",
            }
        )

    summary = {
        "student_total": len(profiles),
        "record_total": len(records),
        "present_today": sum(1 for record in records if record["date"] == today and record["status"] == "Present"),
        "absent_today": sum(1 for record in records if record["date"] == today and record["status"] == "Absent"),
    }

    return students, summary


def get_model_setup_message():
    if cv2 is None:
        return "OpenCV is not installed. Run pip install -r requirement.txt and restart the app."

    if not os.path.isfile(FACE_DETECTOR_MODEL) or not os.path.isfile(FACE_RECOGNIZER_MODEL):
        return "Face-vector model files are missing. Download the YuNet and SFace models into the models folder."

    detector, recognizer = get_face_models()
    if detector is None or recognizer is None:
        return "Face-vector models could not be loaded. Verify the files in the models folder."

    return None


def get_camera_form_values(form_data):
    camera_source = (form_data.get("camera_source") or "webcam").strip().lower()
    if camera_source not in {"webcam", "phone"}:
        camera_source = "webcam"

    camera_url = (form_data.get("camera_url") or "").strip()
    return camera_source, camera_url


init_embedding_db()


def mark_absent_for_non_matched(matched_ids):
    if not USE_MONGODB or attendance_collection is None or students_collection is None:
        return

    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    threshold = now - timedelta(hours=23)

    for student in students_collection.find({}):
        sid = student.get("student_id")
        name = student.get("student_name", sid)
        if sid in matched_ids:
            continue

        latest = attendance_collection.find_one(
            {"student_id": sid},
            sort=[("timestamp", -1)]
        )

        if latest is None or latest.get("timestamp") is None or latest["timestamp"] < threshold:
            already_absent = attendance_collection.find_one(
                {"student_id": sid, "date": today, "status": "Absent"}
            )
            if already_absent is None:
                save_attendance_mongodb(sid, name, status="Absent")


# ================= HOME ================= #

@app.route("/")
def home():
    student_count = count_registered_students()
    
    attendance_count = 0
    if USE_MONGODB and attendance_collection:
        attendance_count = attendance_collection.count_documents({})
    elif os.path.isfile(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, newline="") as f:
            attendance_count = sum(1 for _ in csv.reader(f)) - 1

    now = datetime.now()
    current_date = now.strftime("%A, %B %d, %Y")
    current_time = now.strftime("%I:%M %p")

    return render_template(
        "index.html",
        student_count=student_count,
        attendance_count=max(attendance_count, 0),
        current_date=current_date,
        current_time=current_time,
        use_mongodb=USE_MONGODB,
    )


# ================= REGISTER ================= #

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        model_setup_message = get_model_setup_message()
        if model_setup_message:
            return render_template(
                "status.html",
                title="Setup Needed",
                message=model_setup_message,
            )

        student_id = request.form["student_id"].strip()
        student_name = request.form["student_name"].strip()
        camera_source, camera_url = get_camera_form_values(request.form)

        if not student_id or not student_name:
            return render_template(
                "status.html",
                title="Invalid Input",
                message="Please enter both Student ID and Student Name.",
            )

        if student_exists(student_id):
            return render_template(
                "status.html",
                title="Student Already Registered",
                message=f"Student ID {student_id} already has a saved face vector. Use a different ID or remove the old record first.",
            )

        folder_name = f"{student_id}_{student_name}"
        save_path = os.path.join(DATASET_PATH, folder_name)
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        if USE_MONGODB and students_collection:
            students_collection.insert_one({
                "student_id": student_id,
                "student_name": student_name,
                "registered_at": datetime.now()
            })

        detector, recognizer = get_face_models()
        if detector is None or recognizer is None:
            return render_template(
                "status.html",
                title="Model Error",
                message="Face-vector models could not be loaded. Verify the files in the models folder.",
            )

        cam = open_camera(camera_source, camera_url)
        if cam is None:
            return render_template(
                "status.html",
                title="Camera Error",
                message="Unable to access the selected camera source. For phone mode, enter a working stream URL such as an IP Webcam or DroidCam address.",
            )

        count = 0
        captured_embeddings = []
        sample_image_path = None
        prepare_window("Register Student")

        while True:
            ret, frame = cam.read()
            if not ret:
                break

            faces = detect_faces_bgr(frame, detector)
            primary_face = get_primary_face(faces)
            if primary_face is not None:
                embedding, selected_face = extract_face_embedding(frame, detector, recognizer, primary_face)
                x, y, w, h = face_box_to_rect(selected_face)
                count += 1
                face_image = frame[max(y, 0):max(y, 0) + max(h, 1), max(x, 0):max(x, 0) + max(w, 1)]
                file_name = os.path.join(save_path, f"{count}.jpg")
                if face_image.size > 0:
                    cv2.imwrite(file_name, face_image)
                    sample_image_path = file_name
                if embedding is not None:
                    captured_embeddings.append(embedding)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (24, 165, 255), 2)
                cv2.putText(
                    frame,
                    f"Capturing {count}/50",
                    (20, 40),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (255, 255, 255),
                    2,
                )
            cv2.putText(
                frame,
                "Press ESC to stop capture",
                (20, 76),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Register Student", frame)
            if count >= 50:
                break
            if cv2.waitKey(1) == 27:
                break

        cam.release()
        cv2.destroyAllWindows()

        if not captured_embeddings:
            return render_template(
                "status.html",
                title="No Face Captured",
                message="No usable face vectors were captured. Try again in better lighting and face the camera directly.",
            )

        average_embedding = np.mean(np.vstack(captured_embeddings), axis=0)
        save_student_embedding(
            student_id,
            student_name,
            average_embedding,
            len(captured_embeddings),
            sample_image_path,
        )

        return render_template(
            "status.html",
            title="Registration Complete",
            message=f"Saved {len(captured_embeddings)} face vectors and images for {student_name}.",
        )

    return render_template("register.html")


# ================= ATTENDANCE ================= #

@app.route("/attendance", methods=["GET", "POST"])
def attendance():
    if request.method == "GET":
        return render_template("attendance.html")

    model_setup_message = get_model_setup_message()
    if model_setup_message:
        return render_template(
            "status.html",
            title="Setup Needed",
            message=model_setup_message,
        )

    students = load_student_embeddings()
    if len(students) == 0:
        return render_template(
            "status.html",
            title="No Registered Students",
            message="Register at least one student and save a face vector before taking attendance.",
        )

    detector, recognizer = get_face_models()
    camera_source, camera_url = get_camera_form_values(request.form)

    cam = open_camera(camera_source, camera_url)
    if cam is None:
        return render_template(
            "status.html",
            title="Camera Error",
            message="Unable to access the selected camera source. For phone mode, enter a working stream URL such as an IP Webcam or DroidCam address.",
        )

    marked_students = set()
    prepare_window("AI Attendance System")

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        faces = detect_faces_bgr(frame, detector)

        if len(faces) > 0:
            for face in faces:
                embedding, selected_face = extract_face_embedding(frame, detector, recognizer, face)
                if embedding is None:
                    continue

                x, y, w, h = face_box_to_rect(selected_face)
                student, similarity = match_student_embedding(embedding, students)

                if student is not None:
                    student_id = student["student_id"]
                    display_name = student["student_name"]
                    if student_id not in marked_students:
                        marked_students.add(student_id)
                        save_attendance(student_id, display_name, status="Present")
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (34, 197, 94), 2)
                    cv2.putText(
                        frame,
                        f"{display_name} {similarity:.2f}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )
                else:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (219, 39, 119), 2)
                    cv2.putText(
                        frame,
                        "Unknown",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )

        cv2.putText(
            frame,
            "Press ESC to finish attendance",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.imshow("AI Attendance System", frame)
        if cv2.waitKey(1) == 27:
            break

    if USE_MONGODB and attendance_collection and students_collection:
        mark_absent_for_non_matched(marked_students)

    cam.release()
    cv2.destroyAllWindows()

    return render_template(
        "status.html",
        title="Attendance Completed",
        message=f"Marked {len(marked_students)} student(s).",
    )


# ================= DASHBOARD ================= #

@app.route("/dashboard")
def dashboard():
    records = fetch_attendance_records()
    profiles = load_student_profiles()
    students, summary = build_student_dashboard(profiles, records)

    return render_template(
        "dashboard.html",
        records=records[:100],
        students=students,
        summary=summary,
        use_mongodb=USE_MONGODB,
    )


@app.route("/student-photo/<student_id>")
def student_photo(student_id):
    with get_embedding_connection() as conn:
        row = conn.execute(
            "SELECT sample_image_path FROM student_embeddings WHERE student_id = ?",
            (student_id,),
        ).fetchone()

    if row is None or not row["sample_image_path"]:
        abort(404)

    image_path = row["sample_image_path"]
    if not os.path.isfile(image_path):
        abort(404)

    return send_file(image_path)


@app.route("/verify-photo", methods=["GET", "POST"])
def verify_photo():
    if request.method == "POST":
        model_setup_message = get_model_setup_message()
        if model_setup_message:
            return render_template(
                "status.html",
                title="Setup Needed",
                message=model_setup_message,
            )

        students = load_student_embeddings()
        if len(students) == 0:
            return render_template(
                "status.html",
                title="No Registered Students",
                message="Register a student first so there is a face vector to compare against.",
            )

        uploaded_file = request.files.get("photo")
        if uploaded_file is None or uploaded_file.filename == "":
            return render_template(
                "status.html",
                title="No Photo Selected",
                message="Choose a face photo to verify.",
            )

        file_bytes = uploaded_file.read()
        if not file_bytes:
            return render_template(
                "status.html",
                title="Invalid Photo",
                message="The uploaded file was empty.",
            )

        image_array = np.frombuffer(file_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR) if cv2 is not None else None
        if image is None:
            return render_template(
                "status.html",
                title="Invalid Photo",
                message="The uploaded file could not be read as an image.",
            )

        detector, recognizer = get_face_models()
        embedding, _ = extract_face_embedding(image, detector, recognizer)
        if embedding is None:
            return render_template(
                "status.html",
                title="Face Not Found",
                message="No clear face was found in the uploaded photo.",
            )

        student, similarity = match_student_embedding(embedding, students)
        if student is None:
            return render_template(
                "status.html",
                title="No Match Found",
                message=f"The uploaded face did not match any saved student vector. Best similarity score: {similarity:.2f}.",
            )

        return render_template(
            "status.html",
            title="Face Match Found",
            message=f"Matched {student['student_name']} ({student['student_id']}) with similarity score {similarity:.2f}.",
        )

    return render_template("verify_photo.html")


# ================= SETTINGS ================= #

@app.route("/settings")
def settings():
    return render_template(
        "settings.html",
        mongo_uri=MONGO_URI if MONGO_URI else "",
        use_mongodb=USE_MONGODB
    )


# ================= RUN ================= #

if __name__ == "__main__":
    init_embedding_db()
    app.run(debug=True, use_reloader=False)
