import sqlite3

connection = sqlite3.connect("attendance.db")
cursor = connection.cursor()

student_id = input("Enter Student ID: ")
name = input("Enter Student Name: ")
department = input("Enter Department: ")
section = input("Enter Section: ")

try:
    cursor.execute("""
    INSERT INTO students (student_id, name, department, section)
    VALUES (?, ?, ?, ?)
    """, (student_id, name, department, section))

    connection.commit()
    print("\nStudent added successfully! ✅")

except sqlite3.IntegrityError:
    print("\nThis Student ID already exists! ❌")

connection.close()