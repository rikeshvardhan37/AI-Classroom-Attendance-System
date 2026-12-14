import sqlite3
import os
import pickle
from deepface import DeepFace


DATABASE = "attendance.db"

CSV_FILE = "student_data/students.csv"

PHOTO_FOLDER = "student_data/photos"

ENCODINGS_FILE = "face_encodings.pkl"


def import_students():

    print("\n================================")
    print("ONE-TIME STUDENT DATABASE SETUP")
    print("================================\n")

    # Check CSV
    if not os.path.exists(CSV_FILE):
        print("❌ students.csv not found!")
        return

    # Check photo folder
    if not os.path.exists(PHOTO_FOLDER):
        print("❌ Student photos folder not found!")
        return

    # Connect to database
    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    # Read CSV
    with open(CSV_FILE, "r", encoding="utf-8") as file:

        lines = file.readlines()

    # Remove header
    rows = lines[1:]

    if not rows:
        print("❌ No students found in students.csv")
        connection.close()
        return

    imported = 0

    for line in rows:

        line = line.strip()

        if not line:
            continue

        parts = line.split(",")

        if len(parts) < 4:
            print("❌ Invalid row:", line)
            continue

        student_id = parts[0].strip()
        name = parts[1].strip()
        department = parts[2].strip()
        section = parts[3].strip()

        print("\nProcessing:", student_id, "-", name)

        # Find student's photo
        photo_path = None

        possible_extensions = [
            ".jpg",
            ".jpeg",
            ".png",
            ".JPG",
            ".JPEG",
            ".PNG"
        ]

        for extension in possible_extensions:

            test_path = os.path.join(
                PHOTO_FOLDER,
                student_id + extension
            )

            if os.path.exists(test_path):
                photo_path = test_path
                break

        if photo_path is None:

            print("❌ Photo not found for:", student_id)
            continue

        print("Photo:", photo_path)

        # Insert/update student
        cursor.execute("""
            INSERT INTO students
            (student_id, name, department, section, photo_path)
            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(student_id)
            DO UPDATE SET
                name = excluded.name,
                department = excluded.department,
                section = excluded.section,
                photo_path = excluded.photo_path
        """, (
            student_id,
            name,
            department,
            section,
            photo_path
        ))

        connection.commit()

        print("✅ Student added to database")

        imported += 1

    connection.close()

    print("\n================================")
    print("DATABASE IMPORT COMPLETE")
    print("Students processed:", imported)
    print("================================")


def generate_face_encodings():

    print("\n================================")
    print("GENERATING FACE ENCODINGS")
    print("================================\n")

    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute("""
        SELECT student_id, name, photo_path
        FROM students
        WHERE photo_path IS NOT NULL
    """)

    students = cursor.fetchall()

    connection.close()

    encodings = {}

    for student in students:

        student_id = student["student_id"]
        name = student["name"]
        photo_path = student["photo_path"]

        print("\nProcessing:", student_id, "-", name)

        if not os.path.exists(photo_path):

            print("❌ Photo not found")
            continue

        try:

            result = DeepFace.represent(
                img_path=photo_path,
                model_name="Facenet512",
                detector_backend="opencv",
                enforce_detection=True
            )

            if len(result) > 0:

                encodings[student_id] = {
                    "name": name,
                    "embedding": result[0]["embedding"]
                }

                print("✅ Face encoding created")

        except Exception as error:

            print("❌ Face processing failed")
            print("Error:", error)

    with open(ENCODINGS_FILE, "wb") as file:

        pickle.dump(encodings, file)

    print("\n================================")
    print("FACE ENCODING COMPLETE")
    print("Students encoded:", len(encodings))
    print("Saved as:", ENCODINGS_FILE)
    print("================================")


if __name__ == "__main__":

    import_students()

    generate_face_encodings()

    print("\n================================")
    print("ONE-TIME SETUP FINISHED ✅")
    print("================================")