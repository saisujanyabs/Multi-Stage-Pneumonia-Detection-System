import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.database import init_db
import os
import tempfile

client = TestClient(app)

@pytest.fixture(scope="module", autouse=True)
def setup_database():
    """Set up test database"""
    # Use temporary database for tests
    test_db = tempfile.NamedTemporaryFile(delete=False)
    test_db.close()

    # Override database URL for tests
    os.environ["DATABASE_URL"] = f"sqlite:///{test_db.name}"

    # Initialize database
    init_db()

    yield

    # Cleanup
    os.unlink(test_db.name)

def test_root_endpoint():
    """Test root endpoint returns correct response"""
    response = client.get("/")
    assert response.status_code == 200
    assert "Pneumonia AI System" in response.text

def test_dashboard_endpoint():
    """Test dashboard endpoint serves HTML"""
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "Clinical AI Dashboard" in response.text

def test_analytics_endpoint():
    """Test analytics endpoint returns data"""
    response = client.get("/analytics")
    assert response.status_code == 200
    data = response.json()
    assert "success" in data
    assert data["success"] == True

def test_patients_endpoint():
    """Test patients endpoint returns data"""
    response = client.get("/patients")
    assert response.status_code == 200
    data = response.json()
    assert "success" in data
    assert data["success"] == True
    assert "patients" in data

def test_predict_endpoint_invalid_image():
    """Test predict endpoint with invalid data"""
    response = client.post("/predict", data={"name": "Test", "age": "30", "gender": "Male"})
    assert response.status_code == 422  # Validation error

def test_delete_patient_invalid_id():
    """Test delete endpoint with invalid ID"""
    response = client.delete("/patients/99999")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] == False

# Integration test for full prediction flow would require actual image files
# and is omitted here for simplicity