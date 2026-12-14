from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
import sqlite3
import io
import os
import pickle
import secrets
import numpy as np
from datetime import datetime, timedelta
from functools import wraps
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from deepface import DeepFace

app = Flask(__name__)

# Keep a stable secret key between restarts without asking the user to configure
# it manually. For a deployed server, set FLASK_SECRET_KEY in the environment.
os.makedirs("instance", exist_ok=True)
secret_key_file = os.path.join("instance", "flask_secret_key")
if os.environ.get("FLASK_SECRET_KEY"):
    app.secret_key = os.environ["FLASK_SECRET_KEY"]
else:
    if not os.path.exists(secret_key_file):
        with open(secret_key_file, "w", encoding="utf-8") as secret_file:
            secret_file.write(secrets.token_hex(32))
    with open(secret_key_file, "r", encoding="utf-8") as secret_file:
        app.secret_key = secret_file.read().strip()

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# ==============================
# FOLDERS
# ==============================

STUDENT_PHOTO_FOLDER = "static/student_photos"
CLASSROOM_PHOTO_FOLDER = "classroom_photos"
ENCODINGS_FILE = "face_encodings.pkl"

os.makedirs(STUDENT_PHOTO_FOLDER, exist_ok=True)
os.makedirs(CLASSROOM_PHOTO_FOLDER, exist_ok=True)


# ==============================
# DATABASE
# ==============================

def get_database():
    connection = sqlite3.connect("attendance.db")
    connection.row_factory = sqlite3.Row
    return connection


# ==============================
# AUTHENTICATION & ROLE ACCESS
# ==============================

def initialize_auth_tables():
    """Create authentication tables without deleting existing student data."""
    connection = get_database()
    cursor = connection.cursor()
    # Ensure the core tables exist on a fresh installation. Existing tables
    # are left untouched; only the missing photo_path column is added if needed.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            section TEXT NOT NULL,
            photo_path TEXT
        )
    """)
    student_columns = [row[1] for row in cursor.execute("PRAGMA table_info(students)").fetchall()]
    if "photo_path" not in student_columns:
        cursor.execute("ALTER TABLE students ADD COLUMN photo_path TEXT")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            session TEXT NOT NULL,
            status TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS teachers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            department TEXT NOT NULL DEFAULT '',
            section TEXT NOT NULL DEFAULT '',
            password_hash TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )
    """)
    connection.commit()
    connection.close()


def role_required(*allowed_roles):
    def decorator(view_function):
        @wraps(view_function)
        def wrapped_view(*args, **kwargs):
            current_role = session.get("role")
            if not current_role:
                return redirect(url_for("home"))
            if current_role not in allowed_roles:
                flash("You do not have permission to access that page.", "error")
                if current_role == "admin":
                    return redirect(url_for("admin_dashboard"))
                return redirect(url_for("teacher_dashboard"))
            return view_function(*args, **kwargs)
        return wrapped_view
    return decorator


def is_local_request():
    # First admin setup is only exposed on the machine running Flask.
    return request.remote_addr in ("127.0.0.1", "::1")


# ==============================
# SYSTEM SETTINGS
# ==============================

DEFAULT_SYSTEM_SETTINGS = {
    "college_name": "Classroom AI Attendance System",
    "college_email": "",
    "college_phone": "",
    "morning_start": "08:00",
    "afternoon_start": "12:00",
    "minimum_attendance": "75",
    "face_threshold": "0.30",
}


def initialize_system_settings():
    """Create settings storage and seed defaults without changing existing data."""
    connection = get_database()
    connection.execute("""
        CREATE TABLE IF NOT EXISTS system_settings (
            setting_key TEXT PRIMARY KEY,
            setting_value TEXT NOT NULL
        )
    """)
    for key, value in DEFAULT_SYSTEM_SETTINGS.items():
        connection.execute(
            "INSERT OR IGNORE INTO system_settings (setting_key, setting_value) VALUES (?, ?)",
            (key, value)
        )
    connection.commit()
    connection.close()


def get_system_settings():
    settings = dict(DEFAULT_SYSTEM_SETTINGS)
    connection = get_database()
    try:
        rows = connection.execute(
            "SELECT setting_key, setting_value FROM system_settings"
        ).fetchall()
        settings.update({row["setting_key"]: row["setting_value"] for row in rows})
    except sqlite3.OperationalError:
        pass
    finally:
        connection.close()
    return settings


initialize_auth_tables()
initialize_system_settings()



# ==============================
# STUDENT FACE-DATA HELPERS
# ==============================

def load_face_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        return {}
    try:
        with open(ENCODINGS_FILE, "rb") as file:
            data = pickle.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, pickle.PickleError, EOFError):
        return {}


def save_face_encodings(encodings):
    """Write the encoding file atomically so an interrupted save won't corrupt it."""
    temporary_file = ENCODINGS_FILE + ".tmp"
    with open(temporary_file, "wb") as file:
        pickle.dump(encodings, file)
    os.replace(temporary_file, ENCODINGS_FILE)


def safe_remove_student_photo(photo_path):
    """Only remove files stored inside the configured student-photo folder."""
    if not photo_path:
        return
    root = os.path.abspath(STUDENT_PHOTO_FOLDER)
    candidate = os.path.abspath(photo_path)
    try:
        if os.path.commonpath([root, candidate]) == root and os.path.isfile(candidate):
            os.remove(candidate)
    except (ValueError, OSError):
        pass


# ==============================
# FACE DISTANCE
# ==============================

def cosine_distance(embedding1, embedding2):

    embedding1 = np.array(embedding1)
    embedding2 = np.array(embedding2)

    return 1 - (
        np.dot(embedding1, embedding2)
        / (
            np.linalg.norm(embedding1)
            * np.linalg.norm(embedding2)
        )
    )


# ==============================
# DETERMINE SESSION
# ==============================

def get_session():
    settings = get_system_settings()
    try:
        cutoff = datetime.strptime(settings.get("afternoon_start", "12:00"), "%H:%M").time()
    except ValueError:
        cutoff = datetime.strptime("12:00", "%H:%M").time()
    return "morning" if datetime.now().time() < cutoff else "afternoon"


# ==============================
# DASHBOARD
# ==============================

@app.route("/")
def home():
    # Show the animated welcome screen before the portal.
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    if session.get("role") == "teacher":
        return redirect(url_for("teacher_dashboard"))
    return render_template("intro.html")


@app.route("/portal")
def portal():
    # Destination after the intro animation.
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    if session.get("role") == "teacher":
        return redirect(url_for("teacher_dashboard"))
    return render_template("portal.html")


@app.route("/admin/setup", methods=["GET", "POST"])
def setup_admin():
    connection = get_database()
    count = connection.execute("SELECT COUNT(*) FROM admins").fetchone()[0]
    connection.close()

    if count > 0:
        flash("The initial administrator has already been created. Please log in.", "info")
        return redirect(url_for("admin_login"))
    if not is_local_request():
        return "Initial admin setup is only available from the computer running the application.", 403

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not username or not password:
            flash("Please complete every field.", "error")
        elif len(password) < 10:
            flash("Use a password with at least 10 characters.", "error")
        elif password != confirm_password:
            flash("The passwords do not match.", "error")
        else:
            connection = get_database()
            try:
                connection.execute(
                    "INSERT INTO admins (username, full_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (username, full_name, generate_password_hash(password), datetime.now().isoformat(timespec="seconds"))
                )
                connection.commit()
                flash("Administrator account created. You can now log in.", "success")
                return redirect(url_for("admin_login"))
            except sqlite3.IntegrityError:
                flash("That username is already in use.", "error")
            finally:
                connection.close()

    return render_template("setup_admin.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        connection = get_database()
        admin = connection.execute("SELECT * FROM admins WHERE username = ?", (username,)).fetchone()
        connection.close()
        if admin and check_password_hash(admin["password_hash"], password):
            session.clear()
            session["user_id"] = admin["id"]
            session["username"] = admin["username"]
            session["full_name"] = admin["full_name"]
            session["role"] = "admin"
            return redirect(url_for("admin_dashboard"))
        flash("Invalid administrator username or password.", "error")
    return render_template("login.html", portal_role="admin", page_title="Administrator Login")


@app.route("/teacher/login", methods=["GET", "POST"])
def teacher_login():
    if session.get("role") == "teacher":
        return redirect(url_for("teacher_dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        connection = get_database()
        teacher = connection.execute(
            "SELECT * FROM teachers WHERE username = ? AND is_active = 1", (username,)
        ).fetchone()
        connection.close()
        if teacher and check_password_hash(teacher["password_hash"], password):
            session.clear()
            session["user_id"] = teacher["id"]
            session["username"] = teacher["username"]
            session["full_name"] = teacher["full_name"]
            session["department"] = teacher["department"]
            session["section"] = teacher["section"]
            session["role"] = "teacher"
            return redirect(url_for("teacher_dashboard"))
        flash("Invalid teacher username or password, or account is inactive.", "error")
    return render_template("login.html", portal_role="teacher", page_title="Teacher Login")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("home"))


@app.route("/admin/dashboard")
@role_required("admin")
def admin_dashboard():
    connection = get_database()
    cursor = connection.cursor()
    try:
        total_students = cursor.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    except sqlite3.OperationalError:
        total_students = 0
    try:
        total_teachers = cursor.execute("SELECT COUNT(*) FROM teachers WHERE is_active = 1").fetchone()[0]
    except sqlite3.OperationalError:
        total_teachers = 0
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        today_records = cursor.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today,)).fetchone()[0]
    except sqlite3.OperationalError:
        today_records = 0
    connection.close()
    return render_template(
        "admin_dashboard.html",
        total_students=total_students,
        total_teachers=total_teachers,
        today_records=today_records
    )


@app.route("/teacher/dashboard")
@role_required("teacher")
def teacher_dashboard():
    return render_template("teacher_dashboard.html")


# ==============================
# UPLOAD CLASSROOM PHOTO
# ==============================

@app.route("/upload-attendance", methods=["GET", "POST"])
@role_required("teacher")
def upload_attendance():

    if request.method == "GET":
        return render_template("upload_attendance.html")


    photo = request.files.get("photo")

    if not photo or not photo.filename:
        return render_template(
            "upload_attendance.html",
            message="Please select a classroom photo."
        )


    # ==============================
    # SAVE CLASSROOM PHOTO
    # ==============================

    filename = secure_filename(photo.filename)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = timestamp + "_" + filename

    photo_path = os.path.join(
        CLASSROOM_PHOTO_FOLDER,
        filename
    )

    photo.save(photo_path)


    # ==============================
    # LOAD REGISTERED FACE DATA
    # ==============================

    if not os.path.exists(ENCODINGS_FILE):

        return render_template(
            "upload_attendance.html",
            message="Face database not found. Please generate face encodings first."
        )


    with open(ENCODINGS_FILE, "rb") as file:
        known_students = pickle.load(file)


    if not known_students:

        return render_template(
            "upload_attendance.html",
            message="No registered students found."
        )


    # ==============================
    # CURRENT DATE & SESSION
    # ==============================

    today = datetime.now().strftime("%Y-%m-%d")
    session = get_session()


    print("\n================================")
    print("CLASSROOM ATTENDANCE")
    print("================================")

    print("Date:", today)
    print("Session:", session)
    print("Students:", len(known_students))


    # ==============================
    # FACE DETECTION
    # ==============================

    try:

        detected_faces = DeepFace.represent(
            img_path=photo_path,
            model_name="Facenet512",
            detector_backend="retinaface",
            enforce_detection=False
        )

    except Exception as e:

        print("Face detection error:", e)

        return render_template(
            "upload_attendance.html",
            message="Could not process the classroom photo."
        )


    print("Faces detected:", len(detected_faces))


    # ==============================
    # RECOGNIZE STUDENTS
    # ==============================

    settings = get_system_settings()
    try:
        THRESHOLD = float(settings.get("face_threshold", "0.30"))
    except (TypeError, ValueError):
        THRESHOLD = 0.30

    present_students = set()


    for index, face in enumerate(
        detected_faces,
        start=1
    ):

        classroom_embedding = face["embedding"]

        best_student = None
        best_distance = 999


        for student_id, student_data in known_students.items():

            registered_embedding = student_data["embedding"]

            distance = cosine_distance(
                classroom_embedding,
                registered_embedding
            )


            if distance < best_distance:

                best_distance = distance
                best_student = student_id


        print(
            "Face",
            index,
            "Best:",
            best_student,
            "Distance:",
            round(best_distance, 4)
        )


        if (
            best_student is not None
            and best_distance <= THRESHOLD
        ):

            present_students.add(best_student)


    # ==============================
    # UPDATE DATABASE
    # ==============================

    connection = get_database()
    cursor = connection.cursor()


    # First remove previous records
    # for this date/session.
    #
    # This prevents duplicate records
    # if teacher uploads the photo again.

    cursor.execute("""
        DELETE FROM attendance
        WHERE date = ?
        AND session = ?
    """, (today, session))


    # ==============================
    # MARK ALL STUDENTS
    # ==============================

    for student_id in known_students:

        if student_id in present_students:

            status = "Present"

        else:

            status = "Absent"


        current_time = datetime.now().strftime("%H:%M:%S")


        cursor.execute("""
            INSERT INTO attendance
            (student_id, date, time, session, status)
            VALUES (?, ?, ?, ?, ?)
        """, (
            student_id,
            today,
            current_time,
            session,
            status
        ))


    connection.commit()


    # ==============================
    # GET NAMES
    # ==============================

    present_list = []

    absent_list = []


    for student_id, student_data in known_students.items():

        if student_id in present_students:

            present_list.append({
                "student_id": student_id,
                "name": student_data["name"]
            })

        else:

            absent_list.append({
                "student_id": student_id,
                "name": student_data["name"]
            })


    connection.close()


    print("\n================================")
    print("ATTENDANCE UPDATED")
    print("================================")

    print("Present:", len(present_list))
    print("Absent:", len(absent_list))


    # ==============================
    # SHOW RESULT
    # ==============================

    return render_template(
        "attendance_result.html",
        present_list=present_list,
        absent_list=absent_list,
        session=session,
        date=today,
        faces_detected=len(detected_faces)
    )



# ==============================
# ADMIN: STUDENT MANAGEMENT
# ==============================

@app.route("/admin/students")
@role_required("admin")
def students():
    search = request.args.get("q", "").strip()
    department = request.args.get("department", "").strip()
    section = request.args.get("section", "").strip()

    connection = get_database()
    query = "SELECT student_id, name, department, section, photo_path FROM students WHERE 1=1"
    params = []
    if search:
        query += " AND (student_id LIKE ? OR name LIKE ?)"
        params.extend([f"%{search}%", f"%{search}%"])
    if department:
        query += " AND department = ?"
        params.append(department)
    if section:
        query += " AND section = ?"
        params.append(section)
    query += " ORDER BY name COLLATE NOCASE"
    student_rows = connection.execute(query, params).fetchall()
    # Prepare browser-safe photo URLs for paths saved on Windows or Linux.
    students_for_page = []
    for row in student_rows:
        item = dict(row)
        photo_path = item.get("photo_path") or ""
        normalized_photo_path = os.path.normpath(photo_path)
        static_root = os.path.abspath("static")
        absolute_photo_path = os.path.abspath(normalized_photo_path)
        try:
            if photo_path and os.path.commonpath([static_root, absolute_photo_path]) == static_root:
                item["photo_url"] = url_for("static", filename=os.path.relpath(absolute_photo_path, static_root).replace(os.sep, "/"))
            else:
                item["photo_url"] = None
        except ValueError:
            item["photo_url"] = None
        students_for_page.append(item)
    departments = [row[0] for row in connection.execute(
        "SELECT DISTINCT department FROM students WHERE department <> '' ORDER BY department"
    ).fetchall()]
    sections = [row[0] for row in connection.execute(
        "SELECT DISTINCT section FROM students WHERE section <> '' ORDER BY section"
    ).fetchall()]
    connection.close()
    return render_template(
        "students.html", students=students_for_page, search=search,
        selected_department=department, selected_section=section,
        departments=departments, sections=sections
    )


@app.route("/admin/students/<student_id>/edit", methods=["GET", "POST"])
@role_required("admin")
def edit_student(student_id):
    connection = get_database()
    student = connection.execute(
        "SELECT student_id, name, department, section, photo_path FROM students WHERE student_id = ?",
        (student_id,)
    ).fetchone()
    connection.close()
    if not student:
        flash("Student record not found.", "error")
        return redirect(url_for("students"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        department = request.form.get("department", "").strip()
        section = request.form.get("section", "").strip()
        photo = request.files.get("photo")

        if not name or not department or not section:
            flash("Name, department and section are required.", "error")
            return render_template("edit_student.html", student=student)

        new_photo_path = None
        new_embedding = None
        if photo and photo.filename:
            extension = os.path.splitext(secure_filename(photo.filename))[1].lower()
            if extension not in (".jpg", ".jpeg", ".png"):
                flash("Please upload a JPG or PNG photo.", "error")
                return render_template("edit_student.html", student=student)

            filename = secure_filename(student_id) + "_" + datetime.now().strftime("%Y%m%d%H%M%S%f") + extension
            new_photo_path = os.path.join(STUDENT_PHOTO_FOLDER, filename)
            photo.save(new_photo_path)
            try:
                representations = DeepFace.represent(
                    img_path=new_photo_path,
                    model_name="Facenet512",
                    detector_backend="opencv",
                    enforce_detection=True
                )
                if not representations:
                    raise ValueError("No face was found in the uploaded photo.")
                new_embedding = representations[0]["embedding"]
            except Exception as error:
                safe_remove_student_photo(new_photo_path)
                flash(f"The new photo could not be encoded. Existing record was not changed. Details: {error}", "error")
                return render_template("edit_student.html", student=student)

        connection = get_database()
        if new_photo_path:
            connection.execute(
                "UPDATE students SET name = ?, department = ?, section = ?, photo_path = ? WHERE student_id = ?",
                (name, department, section, new_photo_path, student_id)
            )
        else:
            connection.execute(
                "UPDATE students SET name = ?, department = ?, section = ? WHERE student_id = ?",
                (name, department, section, student_id)
            )
        connection.commit()
        connection.close()

        if new_photo_path:
            encodings = load_face_encodings()
            encodings[student_id] = {"name": name, "embedding": new_embedding}
            save_face_encodings(encodings)
            safe_remove_student_photo(student["photo_path"])
        else:
            # Keep the existing embedding but synchronize the displayed name.
            encodings = load_face_encodings()
            if student_id in encodings:
                encodings[student_id]["name"] = name
                save_face_encodings(encodings)

        flash("Student details updated successfully.", "success")
        return redirect(url_for("students"))

    return render_template("edit_student.html", student=student)


@app.route("/admin/students/<student_id>/delete", methods=["POST"])
@role_required("admin")
def delete_student(student_id):
    connection = get_database()
    student = connection.execute(
        "SELECT photo_path FROM students WHERE student_id = ?", (student_id,)
    ).fetchone()
    if not student:
        connection.close()
        flash("Student record not found.", "error")
        return redirect(url_for("students"))

    # Remove attendance history belonging to this student as part of deletion.
    connection.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
    connection.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
    connection.commit()
    connection.close()

    encodings = load_face_encodings()
    if student_id in encodings:
        encodings.pop(student_id, None)
        save_face_encodings(encodings)
    safe_remove_student_photo(student["photo_path"])

    flash("Student and their attendance history were deleted.", "success")
    return redirect(url_for("students"))


# ==============================
# ADMIN: ADD STUDENT WITH AUTOMATIC FACE ENCODING
# ==============================

@app.route("/add-student", methods=["GET", "POST"])
@role_required("admin")
def add_student():
    if request.method == "GET":
        return render_template("add_student.html")

    student_id = request.form.get("student_id", "").strip()
    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()
    section = request.form.get("section", "").strip()
    photo = request.files.get("photo")

    if not all([student_id, name, department, section]):
        flash("Please complete all student details.", "error")
        return redirect(url_for("add_student"))

    if not photo or not photo.filename:
        flash("Please select a student photograph.", "error")
        return redirect(url_for("add_student"))

    safe_student_id = secure_filename(student_id)
    if not safe_student_id:
        flash("Student ID contains invalid characters.", "error")
        return redirect(url_for("add_student"))

    extension = os.path.splitext(secure_filename(photo.filename))[1].lower()
    if extension not in (".jpg", ".jpeg", ".png"):
        flash("Please upload a JPG or PNG photograph.", "error")
        return redirect(url_for("add_student"))

    # Use a unique filename so a repeated registration attempt cannot overwrite
    # another student's photograph.
    filename = f"{safe_student_id}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}{extension}"
    photo_path = os.path.join(STUDENT_PHOTO_FOLDER, filename)
    photo.save(photo_path)

    # Generate the embedding before creating the student record. A registration
    # photo must contain exactly one detectable face.
    try:
        representations = DeepFace.represent(
            img_path=photo_path,
            model_name="Facenet512",
            detector_backend="opencv",
            enforce_detection=True
        )
        if len(representations) != 1:
            raise ValueError(
                f"Expected exactly one face in the student photo, but detected {len(representations)}."
            )
        embedding = representations[0]["embedding"]
        if not embedding:
            raise ValueError("FaceNet512 returned an empty embedding.")
    except Exception as error:
        safe_remove_student_photo(photo_path)
        app.logger.exception("Face encoding failed for student %s", student_id)
        flash(
            "Student was not registered because the photo could not be encoded. "
            "Use a clear, front-facing photo containing only one face. "
            f"Details: {error}",
            "error"
        )
        return redirect(url_for("add_student"))

    connection = get_database()
    try:
        # Check duplicate ID before changing the encoding file.
        existing = connection.execute(
            "SELECT 1 FROM students WHERE student_id = ?", (student_id,)
        ).fetchone()
        if existing:
            safe_remove_student_photo(photo_path)
            flash("That Student ID is already registered.", "error")
            return redirect(url_for("add_student"))

        # Keep a copy so we can restore the old pickle if the database insert fails.
        old_encodings = load_face_encodings()
        updated_encodings = dict(old_encodings)
        updated_encodings[student_id] = {
            "name": name,
            "embedding": embedding
        }

        connection.execute(
            """INSERT INTO students
               (student_id, name, department, section, photo_path)
               VALUES (?, ?, ?, ?, ?)""",
            (student_id, name, department, section, photo_path)
        )
        save_face_encodings(updated_encodings)
        connection.commit()

    except sqlite3.IntegrityError:
        connection.rollback()
        safe_remove_student_photo(photo_path)
        flash("That Student ID is already registered.", "error")
        return redirect(url_for("add_student"))
    except Exception as error:
        connection.rollback()
        safe_remove_student_photo(photo_path)
        app.logger.exception("Could not save student %s", student_id)
        flash(f"Student registration failed. Details: {error}", "error")
        return redirect(url_for("add_student"))
    finally:
        connection.close()

    flash(
        f"{name} was registered successfully and their FaceNet512 encoding was generated.",
        "success"
    )
    return redirect(url_for("students"))

# ==============================
# RUN APPLICATION
# ==============================
# ==============================
# ATTENDANCE REPORT
# ==============================

@app.route("/report")
@role_required("admin", "teacher")
def report():

    connection = get_database()
    cursor = connection.cursor()

    today = datetime.now().strftime("%Y-%m-%d")

    cursor.execute("""
        SELECT
            s.student_id,
            s.name,

            MAX(CASE
                WHEN a.session = 'morning'
                AND a.status = 'Present'
                THEN 1 ELSE 0
            END) AS morning_present,

            MAX(CASE
                WHEN a.session = 'afternoon'
                AND a.status = 'Present'
                THEN 1 ELSE 0
            END) AS afternoon_present

        FROM students s

        LEFT JOIN attendance a
        ON s.student_id = a.student_id
        AND a.date = ?

        GROUP BY s.student_id, s.name

        ORDER BY s.student_id
    """, (today,))

    students = cursor.fetchall()

    connection.close()

    report_data = []

    for student in students:

        morning = "Present" if student["morning_present"] else "Absent"
        afternoon = "Present" if student["afternoon_present"] else "Absent"

        if morning == "Present" and afternoon == "Present":
            overall = "Present Both"

        elif morning == "Present" and afternoon == "Absent":
            overall = "Left After Morning"

        elif morning == "Absent" and afternoon == "Present":
            overall = "Came Afternoon"

        else:
            overall = "Absent Both"

        report_data.append({
            "student_id": student["student_id"],
            "name": student["name"],
            "morning": morning,
            "afternoon": afternoon,
            "overall": overall
        })

    return render_template(
        "report.html",
        report_data=report_data,
        date=today
    )


# ==============================
# ADMIN: ATTENDANCE ANALYTICS
# ==============================
@app.route("/admin/analytics")
@role_required("admin")
def attendance_analytics():
    today = datetime.now().date()
    default_start = (today - timedelta(days=29)).isoformat()
    default_end = today.isoformat()
    start_date = request.args.get("start_date", default_start)
    end_date = request.args.get("end_date", default_end)
    try:
        start_value = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_value = datetime.strptime(end_date, "%Y-%m-%d").date()
        if start_value > end_value:
            raise ValueError
    except ValueError:
        flash("Please choose a valid date range. Showing the last 30 days.", "error")
        start_date, end_date = default_start, default_end

    connection = get_database()
    total_students = connection.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    summary = connection.execute("""SELECT COUNT(*) AS total_sessions,
        COALESCE(SUM(CASE WHEN status='Present' THEN 1 ELSE 0 END),0) AS present_sessions
        FROM attendance WHERE date BETWEEN ? AND ?""", (start_date, end_date)).fetchone()
    total_sessions = summary["total_sessions"] or 0
    present_sessions = summary["present_sessions"] or 0
    overall_rate = round(present_sessions * 100 / total_sessions, 1) if total_sessions else 0
    trend_rows = connection.execute("""SELECT date, COUNT(*) AS total_sessions,
        SUM(CASE WHEN status='Present' THEN 1 ELSE 0 END) AS present_sessions
        FROM attendance WHERE date BETWEEN ? AND ? GROUP BY date ORDER BY date""", (start_date, end_date)).fetchall()
    trend_data = [{"date": r["date"], "rate": round((r["present_sessions"] or 0)*100/r["total_sessions"],1) if r["total_sessions"] else 0,
                   "present": r["present_sessions"] or 0, "total": r["total_sessions"]} for r in trend_rows]
    rows = connection.execute("""SELECT s.student_id, s.name, s.department,
        COUNT(a.id) AS total, COALESCE(SUM(CASE WHEN a.status='Present' THEN 1 ELSE 0 END),0) AS present
        FROM students s LEFT JOIN attendance a ON a.student_id=s.student_id AND a.date BETWEEN ? AND ?
        GROUP BY s.student_id, s.name, s.department ORDER BY s.name COLLATE NOCASE""", (start_date, end_date)).fetchall()
    student_data=[]
    low_attendance=[]
    try:
        attendance_target = int(get_system_settings().get("minimum_attendance", "75"))
    except (TypeError, ValueError):
        attendance_target = 75
    for r in rows:
        total=r["total"] or 0; present=r["present"] or 0
        rate=round(present*100/total,1) if total else None
        item={"student_id":r["student_id"],"name":r["name"],"department":r["department"],"total":total,"present":present,"rate":rate}
        student_data.append(item)
        if rate is not None and rate < attendance_target:
            low_attendance.append(item)
    dept_rows = connection.execute("""SELECT s.department, COUNT(a.id) AS total,
        COALESCE(SUM(CASE WHEN a.status='Present' THEN 1 ELSE 0 END),0) AS present
        FROM students s LEFT JOIN attendance a ON a.student_id=s.student_id AND a.date BETWEEN ? AND ?
        GROUP BY s.department ORDER BY s.department""", (start_date,end_date)).fetchall()
    department_data=[{"department":r["department"] or "Unassigned", "rate":round((r["present"] or 0)*100/r["total"],1) if r["total"] else 0} for r in dept_rows if r["total"]]
    low_attendance_count=len(low_attendance)
    connection.close()
    return render_template("analytics.html", start_date=start_date, end_date=end_date,
        total_students=total_students, total_sessions=total_sessions, present_sessions=present_sessions,
        overall_rate=overall_rate, low_attendance_count=low_attendance_count,
        trend_data=trend_data, department_data=department_data,
        low_attendance=low_attendance, student_data=student_data, attendance_target=attendance_target)


# ==============================
# ADMIN: INDIVIDUAL STUDENT ATTENDANCE SEARCH
# ==============================
@app.route("/admin/student-attendance")
@role_required("admin")
def student_attendance_search():
    query = request.args.get("q", "").strip()
    selected_id = request.args.get("student_id", "").strip()
    end_default = datetime.now().date().isoformat()
    start_default = (datetime.now().date() - timedelta(days=29)).isoformat()
    start_date = request.args.get("start_date", start_default)
    end_date = request.args.get("end_date", end_default)
    try:
        if datetime.strptime(start_date, "%Y-%m-%d").date() > datetime.strptime(end_date, "%Y-%m-%d").date():
            raise ValueError
    except ValueError:
        start_date, end_date = start_default, end_default
        flash("Invalid date range. Showing the last 30 days.", "error")
    connection = get_database()
    matches=[]
    record=None
    history=[]
    if query:
        matches=connection.execute("""SELECT student_id,name,department,section FROM students
            WHERE student_id LIKE ? OR name LIKE ? ORDER BY name COLLATE NOCASE LIMIT 50""",
            (f"%{query}%", f"%{query}%")).fetchall()
        if len(matches)==1 and not selected_id:
            selected_id=matches[0]["student_id"]
    if selected_id:
        record=connection.execute("SELECT student_id,name,department,section FROM students WHERE student_id=?",(selected_id,)).fetchone()
        if record:
            history=connection.execute("""SELECT date,time,session,status FROM attendance
                WHERE student_id=? AND date BETWEEN ? AND ? ORDER BY date DESC, time DESC""",
                (selected_id,start_date,end_date)).fetchall()
    connection.close()
    total=len(history); present=sum(1 for x in history if x["status"]=="Present")
    absent=sum(1 for x in history if x["status"]!="Present")
    rate=round(present*100/total,1) if total else None
    return render_template("student_attendance.html", query=query, matches=matches, record=record,
        history=history, start_date=start_date, end_date=end_date, total=total,
        present=present, absent=absent, rate=rate, selected_id=selected_id)


# ==============================
# ADMIN: SYSTEM SETTINGS
# ==============================

@app.route("/admin/settings", methods=["GET", "POST"])
@role_required("admin")
def system_settings():
    settings = get_system_settings()

    if request.method == "POST":
        college_name = request.form.get("college_name", "").strip()
        college_email = request.form.get("college_email", "").strip()
        college_phone = request.form.get("college_phone", "").strip()
        morning_start = request.form.get("morning_start", "").strip()
        afternoon_start = request.form.get("afternoon_start", "").strip()
        minimum_attendance = request.form.get("minimum_attendance", "").strip()
        face_threshold = request.form.get("face_threshold", "").strip()

        errors = []
        if not college_name:
            errors.append("College / institution name is required.")
        if college_email and ("@" not in college_email or "." not in college_email.split("@")[-1]):
            errors.append("Please enter a valid contact email address.")
        for label, value in (("Morning start time", morning_start), ("Afternoon start time", afternoon_start)):
            try:
                datetime.strptime(value, "%H:%M")
            except ValueError:
                errors.append(f"{label} must be a valid time.")
        try:
            minimum_value = int(minimum_attendance)
            if not 1 <= minimum_value <= 100:
                raise ValueError
        except ValueError:
            errors.append("Minimum attendance must be a whole number from 1 to 100.")
        try:
            threshold_value = float(face_threshold)
            if not 0.05 <= threshold_value <= 0.80:
                raise ValueError
        except ValueError:
            errors.append("Face recognition threshold must be between 0.05 and 0.80.")

        if errors:
            for error in errors:
                flash(error, "error")
            settings.update({
                "college_name": college_name,
                "college_email": college_email,
                "college_phone": college_phone,
                "morning_start": morning_start,
                "afternoon_start": afternoon_start,
                "minimum_attendance": minimum_attendance,
                "face_threshold": face_threshold,
            })
            return render_template("system_settings.html", settings=settings)

        updated = {
            "college_name": college_name,
            "college_email": college_email,
            "college_phone": college_phone,
            "morning_start": morning_start,
            "afternoon_start": afternoon_start,
            "minimum_attendance": str(minimum_value),
            "face_threshold": f"{threshold_value:.2f}",
        }
        connection = get_database()
        connection.executemany(
            """INSERT INTO system_settings (setting_key, setting_value)
               VALUES (?, ?)
               ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value""",
            list(updated.items())
        )
        connection.commit()
        connection.close()
        flash("System settings saved successfully.", "success")
        return redirect(url_for("system_settings"))

    return render_template("system_settings.html", settings=settings)


@app.route("/admin/backup")
@role_required("admin")
def download_database_backup():
    """Create a consistent SQLite snapshot and send it as a downloadable backup."""
    source = get_database()
    snapshot = sqlite3.connect(":memory:")
    try:
        source.backup(snapshot)
        backup_bytes = snapshot.serialize()
    finally:
        snapshot.close()
        source.close()

    backup_file = io.BytesIO(backup_bytes)
    backup_file.seek(0)
    filename = "attendance_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".db"
    return send_file(
        backup_file,
        mimetype="application/x-sqlite3",
        as_attachment=True,
        download_name=filename
    )



# ==============================
# ADMIN: FACE DATA MANAGEMENT
# ==============================

@app.route("/admin/face-data", methods=["GET", "POST"])
@role_required("admin")
def face_data_management():
    message = None
    message_type = "info"

    if request.method == "POST":
        action = request.form.get("action", "").strip()
        student_id = request.form.get("student_id", "").strip()
        encodings = load_face_encodings()

        if action == "delete":
            if student_id in encodings:
                encodings.pop(student_id, None)
                save_face_encodings(encodings)
                message = f"Face encoding for {student_id} was deleted. Student details and attendance history were kept."
                message_type = "success"
            else:
                message = "No face encoding was found for that student."
                message_type = "error"

        elif action == "regenerate":
            connection = get_database()
            if student_id:
                rows = connection.execute(
                    "SELECT student_id, name, photo_path FROM students WHERE student_id = ?",
                    (student_id,)
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT student_id, name, photo_path FROM students ORDER BY name COLLATE NOCASE"
                ).fetchall()
            connection.close()

            regenerated = 0
            failed = []
            for row in rows:
                sid = row["student_id"]
                photo_path = row["photo_path"]
                if not photo_path or not os.path.isfile(photo_path):
                    failed.append(f"{sid} (photo missing)")
                    continue
                try:
                    representations = DeepFace.represent(
                        img_path=photo_path,
                        model_name="Facenet512",
                        detector_backend="opencv",
                        enforce_detection=True
                    )
                    if len(representations) != 1 or not representations[0].get("embedding"):
                        raise ValueError("Expected one detectable face")
                    encodings[sid] = {
                        "name": row["name"],
                        "embedding": representations[0]["embedding"]
                    }
                    regenerated += 1
                except Exception as error:
                    app.logger.warning("Could not regenerate face encoding for %s: %s", sid, error)
                    failed.append(sid)

            save_face_encodings(encodings)
            if failed:
                message = f"Regenerated {regenerated} encoding(s). Could not process: {', '.join(failed[:8])}"
                message_type = "warning"
            else:
                message = f"Successfully regenerated {regenerated} face encoding(s)."
                message_type = "success"
        else:
            message = "Unknown face-data action."
            message_type = "error"

    connection = get_database()
    students = connection.execute(
        "SELECT student_id, name, department, section, photo_path FROM students ORDER BY name COLLATE NOCASE"
    ).fetchall()
    connection.close()

    encodings = load_face_encodings()
    student_rows = []
    encoded_count = 0
    for student in students:
        sid = student["student_id"]
        has_encoding = sid in encodings and bool(encodings[sid].get("embedding"))
        if has_encoding:
            encoded_count += 1
        student_rows.append({
            "student_id": sid,
            "name": student["name"],
            "department": student["department"],
            "section": student["section"],
            "has_photo": bool(student["photo_path"] and os.path.isfile(student["photo_path"])),
            "has_encoding": has_encoding
        })

    return render_template(
        "face_data_management.html",
        students=student_rows,
        total_students=len(student_rows),
        encoded_count=encoded_count,
        missing_count=len(student_rows) - encoded_count,
        message=message,
        message_type=message_type
    )



if __name__ == "__main__":
    app.run(debug=True)