import os
import pickle
import numpy as np
from deepface import DeepFace

CLASSROOM_PHOTO = "classroom_photos/DYGP4483.JPG"
ENCODINGS_FILE = "face_encodings.pkl"

# Face matching threshold
# Lower distance = more similar
THRESHOLD = 0.30


def cosine_distance(embedding1, embedding2):
    embedding1 = np.array(embedding1)
    embedding2 = np.array(embedding2)

    return 1 - (
        np.dot(embedding1, embedding2)
        / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
    )


print("\n================================")
print("CLASSROOM PHOTO ATTENDANCE TEST")
print("================================\n")

# Check files
if not os.path.exists(CLASSROOM_PHOTO):
    print("❌ Classroom photo not found!")
    print("Expected:", CLASSROOM_PHOTO)
    exit()

if not os.path.exists(ENCODINGS_FILE):
    print("❌ Face encodings file not found!")
    exit()

# Load registered student encodings
with open(ENCODINGS_FILE, "rb") as file:
    known_students = pickle.load(file)

print("Registered students:", len(known_students))
print("\nDetecting faces in classroom photo...\n")

try:
    # Detect and create embeddings for all faces
    detected_faces = DeepFace.represent(
        img_path=CLASSROOM_PHOTO,
        model_name="Facenet512",
        detector_backend="retinaface",
        enforce_detection=False
    )

    print("Faces detected:", len(detected_faces))
    print("--------------------------------")

    present_students = set()

    for index, face in enumerate(detected_faces, start=1):

        classroom_embedding = face["embedding"]

        best_student = None
        best_distance = 999

        # Compare this face with every registered student
        for student_id, student_data in known_students.items():

            registered_embedding = student_data["embedding"]

            distance = cosine_distance(
                classroom_embedding,
                registered_embedding
            )

            if distance < best_distance:
                best_distance = distance
                best_student = student_id

        print(f"\nFace {index}")

        if best_student is not None and best_distance <= THRESHOLD:

            student_name = known_students[best_student]["name"]

            print("✅ MATCH FOUND")
            print("Student ID:", best_student)
            print("Name:", student_name)
            print("Distance:", round(best_distance, 4))

            present_students.add(best_student)

        else:

            print("❓ Unknown face")
            print("Closest distance:", round(best_distance, 4))

    print("\n================================")
    print("ATTENDANCE RESULT")
    print("================================")

    if present_students:

        for student_id in present_students:
            print(
                "PRESENT:",
                student_id,
                "-",
                known_students[student_id]["name"]
            )

    else:
        print("No registered students recognized.")

except Exception as e:

    print("\n❌ Face recognition failed")
    print("Error:", e)