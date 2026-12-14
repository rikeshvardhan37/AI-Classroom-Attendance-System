
import pickle
import os

file_path = "face_encodings.pkl"

if not os.path.exists(file_path):
    print("Face encoding file not found!")
else:
    with open(file_path, "rb") as file:
        encodings = pickle.load(file)

    student_id = input("Enter Student ID: ")

    if student_id in encodings:
        print("SUCCESS: Face encoding exists!")
        print("Student:", encodings[student_id]["name"])
    else:
        print("NOT FOUND: Face encoding not generated!")
