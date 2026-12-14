import sqlite3
from datetime import datetime

connection = sqlite3.connect("attendance.db")
cursor = connection.cursor()

# Create students table
cursor.execute("""
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    department TEXT NOT NULL,
    section TEXT NOT NULL
)
""")

# Create attendance table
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

connection.commit()

# Get Student ID
student_id = input("Enter Student ID: ")

# Check student
cursor.execute(
    "SELECT name FROM students WHERE student_id = ?",
    (student_id,)
)

student = cursor.fetchone()

if student is None:
    print("Student not found! ❌")

else:
    print("Student:", student[0])

    # Get current date and time automatically
    now = datetime.now()
    current_time = now.time()

    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    # Automatically determine session
    if current_time >= datetime.strptime("06:00", "%H:%M").time() and \
       current_time <= datetime.strptime("12:00", "%H:%M").time():

        session = "morning"

    elif current_time >= datetime.strptime("12:01", "%H:%M").time() and \
         current_time <= datetime.strptime("18:00", "%H:%M").time():

        session = "afternoon"

    else:
        session = None

    # Outside attendance hours
    if session is None:
        print("Attendance is not available at this time. ❌")

    else:
        # Check duplicate attendance
        cursor.execute("""
        SELECT * FROM attendance
        WHERE student_id = ? AND date = ? AND session = ?
        """, (student_id, date, session))

        existing = cursor.fetchone()

        if existing:
            print("Attendance already marked! ⚠️")
            print("Session:", session.capitalize())

        else:
            cursor.execute("""
            INSERT INTO attendance
            (student_id, date, time, session, status)
            VALUES (?, ?, ?, ?, ?)
            """, (student_id, date, time, session, "Present"))

            connection.commit()

            print("\nAttendance marked successfully! ✅")
            print("Student:", student[0])
            print("Date:", date)
            print("Time:", time)
            print("Session:", session.capitalize())

connection.close()