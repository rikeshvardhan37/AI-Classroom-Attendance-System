import sqlite3
from datetime import datetime

connection = sqlite3.connect("attendance.db")
cursor = connection.cursor()

today = datetime.now().strftime("%Y-%m-%d")

# Get all students
cursor.execute("""
SELECT student_id, name
FROM students
ORDER BY student_id
""")

students = cursor.fetchall()

total_students = len(students)

# Sets of students who attended each session
cursor.execute("""
SELECT student_id
FROM attendance
WHERE date = ?
AND session = 'morning'
AND status = 'Present'
""", (today,))

morning_students = {row[0] for row in cursor.fetchall()}

cursor.execute("""
SELECT student_id
FROM attendance
WHERE date = ?
AND session = 'afternoon'
AND status = 'Present'
""", (today,))

afternoon_students = {row[0] for row in cursor.fetchall()}


# Calculate categories

present_both = morning_students & afternoon_students

morning_only = morning_students - afternoon_students

afternoon_only = afternoon_students - morning_students

absent_both = {
    student_id for student_id, name in students
    if student_id not in morning_students
    and student_id not in afternoon_students
}


print("\n==========================================")
print("          DAILY ATTENDANCE REPORT")
print("==========================================")

print("Date:", today)
print("Total Students:", total_students)

print("\n------------------------------------------")
print("ATTENDANCE SUMMARY")
print("------------------------------------------")

print("Present Morning & Afternoon:", len(present_both))

print("Present Morning, Absent Afternoon:", len(morning_only))

print("Absent Morning, Present Afternoon:", len(afternoon_only))

print("Absent Both Sessions:", len(absent_both))


# Students present in both sessions

print("\n==========================================")
print("PRESENT MORNING & AFTERNOON")
print("==========================================")

for student_id, name in students:

    if student_id in present_both:
        print(student_id, "-", name)


# Students present morning but absent afternoon

print("\n==========================================")
print("PRESENT MORNING BUT ABSENT AFTERNOON")
print("==========================================")

if morning_only:

    for student_id, name in students:

        if student_id in morning_only:
            print(student_id, "-", name)

else:
    print("No students.")


# Students absent morning but present afternoon

print("\n==========================================")
print("ABSENT MORNING BUT PRESENT AFTERNOON")
print("==========================================")

if afternoon_only:

    for student_id, name in students:

        if student_id in afternoon_only:
            print(student_id, "-", name)

else:
    print("No students.")


# Students absent both sessions

print("\n==========================================")
print("ABSENT BOTH MORNING & AFTERNOON")
print("==========================================")

if absent_both:

    for student_id, name in students:

        if student_id in absent_both:
            print(student_id, "-", name)

else:
    print("No students.")


connection.close()