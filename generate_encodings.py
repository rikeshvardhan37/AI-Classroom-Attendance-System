import sqlite3
import os
import pickle
from deepface import DeepFace

DATABASE = "attendance.db"
ENCODINGS_FILE = "face_encodings.pkl"


def generate_encodings():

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

    if not students:
        print("No students with photos found.")
        return

    encodings = {}

    for student in students:

        student_id = student["student_id"]
        name = student["name"]
        photo_path = student["photo_path"]

        print(f"\nProcessing: {student_id} - {name}")

        if not os.path.exists(photo_path):
            print("❌ Photo not found:", photo_path)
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

        except Exception as e:
            print("❌ Could not process photo")
            print("Error:", e)

    with open(ENCODINGS_FILE, "wb") as file:
        pickle.dump(encodings, file)

    print("\n================================")
    print("Face encoding generation complete!")
    print("Students processed:", len(encodings))
    print("Saved as:", ENCODINGS_FILE)
    print("================================")


if __name__ == "__main__":
    generate_encodings()