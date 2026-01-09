"""
API Endpoint Tests
"""
import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Add backend to path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "version" in data
    assert "status" in data
    print("✓ Root endpoint test passed")


def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data
    print("✓ Health check test passed")


def test_model_info():
    """Test model info endpoint"""
    response = client.get("/api/v1/model/info")
    assert response.status_code in [200, 503]  # 503 if model not loaded
    if response.status_code == 200:
        data = response.json()
        assert "model_type" in data
        assert "num_classes" in data
        assert "class_names" in data
        print("✓ Model info test passed")
    else:
        print("⚠️  Model not loaded - skipping model info test")


def test_get_classes():
    """Test get classes endpoint"""
    response = client.get("/api/v1/classes")
    assert response.status_code == 200
    data = response.json()
    assert "classes" in data
    assert "num_classes" in data
    assert len(data["classes"]) == 3
    assert data["classes"] == ["NonStroke", "Ischemic", "Hemorrhagic"]
    print("✓ Get classes test passed")


def test_predict_no_file():
    """Test prediction endpoint without file"""
    response = client.post("/api/v1/predict")
    assert response.status_code == 422  # Unprocessable Entity
    print("✓ Predict without file test passed")


def test_predict_invalid_file():
    """Test prediction with invalid file"""
    files = {"file": ("test.txt", b"invalid data", "text/plain")}
    response = client.post("/api/v1/predict", files=files)
    assert response.status_code in [400, 500, 503]
    print("✓ Predict with invalid file test passed")


def test_batch_predict_empty():
    """Test batch prediction with no files"""
    response = client.post("/api/v1/predict/batch")
    assert response.status_code == 422
    print("✓ Batch predict empty test passed")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("RUNNING API TESTS")
    print("=" * 70 + "\n")
    
    test_root_endpoint()
    test_health_check()
    test_model_info()
    test_get_classes()
    test_predict_no_file()
    test_predict_invalid_file()
    test_batch_predict_empty()
    
    print("\n" + "=" * 70)
    print("✓ ALL TESTS PASSED")
    print("=" * 70)
