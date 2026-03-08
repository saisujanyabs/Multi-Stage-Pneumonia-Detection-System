from fastapi import FastAPI, UploadFile, File, Form, Request, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import numpy as np
import cv2
from backend.predict import predict_xray
from backend.database import save_patient, get_patients, delete_patient
from pathlib import Path
import os
from datetime import datetime

from fastapi.middleware.cors import CORSMiddleware

# Create FastAPI instance
app = FastAPI(
    title="Pneumonia AI Diagnosis API",
    description="Deep Learning based Pneumonia Detection System",
    version="2.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend static files
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

# Home route - serve index.html
@app.get("/")
def home():
    frontend_path = Path(__file__).parent.parent / "frontend" / "index.html"
    if frontend_path.exists():
        return FileResponse(str(frontend_path), media_type="text/html")
    return {"message": "Pneumonia AI System Running"}

# Dashboard route - serve dashboard.html
@app.get("/dashboard")
def dashboard():
    frontend_path = Path(__file__).parent.parent / "frontend" / "dashboard.html"
    if frontend_path.exists():
        return FileResponse(str(frontend_path), media_type="text/html")
    return {"error": "Dashboard not found"}

# Get all patients route with optional filters
@app.get("/patients")
def get_all_patients(
    prediction: str | None = Query(None, description="NORMAL or PNEUMONIA"),
    start_date: str | None = Query(None, description="ISO date yyyy-mm-dd"),
    end_date: str | None = Query(None, description="ISO date yyyy-mm-dd")
):
    try:
        # fetch raw rows then filter in Python for simplicity
        patients = get_patients()

        def in_range(row_date_str: str) -> bool:
            if not (start_date or end_date):
                return True
            try:
                row_dt = datetime.fromisoformat(row_date_str)
            except Exception:
                return True
            if start_date:
                sd = datetime.fromisoformat(start_date)
                if row_dt < sd:
                    return False
            if end_date:
                ed = datetime.fromisoformat(end_date)
                if row_dt > ed:
                    return False
            return True

        # Convert database rows to dictionaries and apply filters
        patient_list = []
        for patient in patients:
            if prediction and patient[5] != prediction:
                continue
            if not in_range(patient[9]):
                continue
            patient_dict = {
                "id": patient[0],
                "name": patient[1],
                "age": patient[2],
                "gender": patient[3],
                "symptoms": patient[4],
                "prediction": patient[5],
                "pneumonia_type": patient[6],
                "confidence": patient[7],
                "severity": patient[8],
                "date": patient[9]
            }
            patient_list.append(patient_dict)
        
        return {"success": True, "patients": patient_list}
    
    except Exception as e:
        return {"success": False, "error": str(e)}

# Get analytics endpoint
@app.get("/analytics")
def get_analytics():
    try:
        patients = get_patients()
        
        if not patients:
            return {
                "success": True,
                "total_patients": 0,
                "normal_count": 0,
                "pneumonia_count": 0,
                "bacterial_count": 0,
                "viral_count": 0,
                "male_count": 0,
                "female_count": 0,
                "avg_confidence": 0,
                "normal_percentage": 0,
                "pneumonia_percentage": 0,
                "severity_breakdown": {
                    "mild": 0,
                    "moderate": 0,
                    "severe": 0,
                    "not_applicable": 0
                },
                "age_range": {"min": 0, "max": 0, "avg": 0}
            }
        
        total = len(patients)
        normal_count = sum(1 for p in patients if p[5] == "NORMAL")
        pneumonia_count = total - normal_count
        
        bacterial_count = sum(1 for p in patients if p[6] == "BACTERIAL")
        viral_count = sum(1 for p in patients if p[6] == "VIRAL")
        
        male_count = sum(1 for p in patients if p[3] == "Male")
        female_count = sum(1 for p in patients if p[3] == "Female")
        
        confidences = [p[7] for p in patients if p[7] is not None]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        # Severity breakdown
        severity_breakdown = {
            "mild": sum(1 for p in patients if p[8] == "Mild"),
            "moderate": sum(1 for p in patients if p[8] == "Moderate"),
            "severe": sum(1 for p in patients if p[8] == "Severe"),
            "not_applicable": sum(1 for p in patients if p[8] == "Not Applicable")
        }
        
        # Age statistics
        ages = [p[2] for p in patients if p[2] and p[2] > 0]
        min_age = min(ages) if ages else 0
        max_age = max(ages) if ages else 0
        avg_age = int(sum(ages) / len(ages)) if ages else 0
        
        return {
            "success": True,
            "total_patients": total,
            "normal_count": normal_count,
            "pneumonia_count": pneumonia_count,
            "bacterial_count": bacterial_count,
            "viral_count": viral_count,
            "male_count": male_count,
            "female_count": female_count,
            "avg_confidence": round(avg_confidence, 2),
            "normal_percentage": round((normal_count / total * 100) if total > 0 else 0, 1),
            "pneumonia_percentage": round((pneumonia_count / total * 100) if total > 0 else 0, 1),
            "severity_breakdown": severity_breakdown,
            "age_range": {
                "min": min_age,
                "max": max_age,
                "avg": avg_age
            }
        }
    
    except Exception as e:
        return {"success": False, "error": str(e)}

# Prediction route
@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):

    # Get form data
    form_data = await request.form()
    name = form_data.get("name", "").strip()
    age_str = form_data.get("age", "").strip()
    gender = form_data.get("gender", "").strip()
    symptoms = form_data.get("symptoms", "").strip()

    contents = await file.read()

    nparr = np.frombuffer(contents, np.uint8)

    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    result = predict_xray(image)

    # Convert age to int, handle empty strings
    try:
        age_int = int(age_str) if age_str else 0
    except ValueError:
        age_int = 0

    # Save result to database
    if result.get("prediction") is not None:

        save_patient(
            name,
            age_int,
            gender,
            symptoms,
            result.get("prediction"),
            result.get("type"),
            result.get("confidence"),
            result.get("severity")
        )

    return result

# Delete patient route
@app.delete("/patients/{patient_id}")
def delete_patient_record(patient_id: int):
    try:
        result = delete_patient(patient_id)
        if result:
            return {"success": True, "message": "Patient deleted successfully"}
        else:
            return {"success": False, "message": "Failed to delete patient"}
    except Exception as e:
        return {"success": False, "error": str(e)}