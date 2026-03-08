import sqlite3

# Connect to database (creates file automatically)
conn = sqlite3.connect("patients.db", check_same_thread=False)

cursor = conn.cursor()

# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER,
    gender TEXT,
    symptoms TEXT,
    prediction TEXT,
    pneumonia_type TEXT,
    confidence REAL,
    severity TEXT,
    date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()


# Function to insert patient record
def save_patient(
        name,
        age,
        gender,
        symptoms,
        prediction,
        pneumonia_type,
        confidence,
        severity
):

    cursor.execute("""
    INSERT INTO patients
    (name, age, gender, symptoms, prediction, pneumonia_type, confidence, severity)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        name,
        age,
        gender,
        symptoms,
        prediction,
        pneumonia_type,
        confidence,
        severity
    ))

    conn.commit()


# Function to fetch all patients
def get_patients():

    cursor.execute("SELECT * FROM patients ORDER BY date DESC")

    return cursor.fetchall()


# Function to delete a patient
def delete_patient(patient_id):
    try:
        cursor.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
        conn.commit()
        return True
    except Exception as e:
        return False