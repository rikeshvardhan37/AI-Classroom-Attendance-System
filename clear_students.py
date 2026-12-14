import sqlite3

connection = sqlite3.connect("attendance.db")
cursor = connection.cursor()

# Delete all attendance records first
cursor.execute("DELETE FROM attendance")

# Delete all students
cursor.execute("DELETE FROM students")

connection.commit()

print("All students and attendance records deleted successfully! ✅")

connection.close()