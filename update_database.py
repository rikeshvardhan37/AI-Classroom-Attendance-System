import sqlite3

connection = sqlite3.connect("attendance.db")
cursor = connection.cursor()

try:
    cursor.execute("""
        ALTER TABLE students
        ADD COLUMN photo_path TEXT
    """)

    connection.commit()
    print("Photo field added successfully! ✅")

except sqlite3.OperationalError:
    print("Photo field already exists. ✅")

connection.close()