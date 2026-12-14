import sqlite3

connection = sqlite3.connect("attendance.db")
cursor = connection.cursor()

print("\n========== STUDENTS ==========\n")

cursor.execute("SELECT * FROM students")

students = cursor.fetchall()

if students:
    for student in students:
        print(student)
else:
    print("No students found.")

print("\n========== ATTENDANCE ==========\n")

cursor.execute("SELECT * FROM attendance")

attendance = cursor.fetchall()

if attendance:
    for record in attendance:
        print(record)
else:
    print("No attendance records found.")

connection.close()