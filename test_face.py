from deepface import DeepFace

student_photo = "static/student_photos/24eg106a35.jpeg"

try:
    result = DeepFace.represent(
        img_path=student_photo,
        model_name="Facenet512",
        detector_backend="opencv"
    )

    print("\nFace detected successfully! ✅")
    print("Face encoding created.")
    print("Number of faces detected:", len(result))

except Exception as e:
    print("\nFace processing failed ❌")
    print("Error:", e)