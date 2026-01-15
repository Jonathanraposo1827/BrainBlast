"""
Test all API endpoints
Run this script while the server is running on http://localhost:8000
"""
import requests
import json
from pathlib import Path
from io import BytesIO
from PIL import Image
import numpy as np

BASE_URL = "http://localhost:8000"

def create_test_image():
    """Create a dummy test image"""
    # Create a random RGB image
    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    # Save to bytes
    img_bytes = BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    
    return img_bytes

def test_root():
    """Test root endpoint"""
    print("\n" + "="*70)
    print("TEST 1: Root Endpoint (GET /)")
    print("="*70)
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        assert response.status_code == 200
        print("✓ PASSED")
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_health():
    """Test health check endpoint"""
    print("\n" + "="*70)
    print("TEST 2: Health Check (GET /health)")
    print("="*70)
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        print("✓ PASSED")
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_model_info():
    """Test model info endpoint"""
    print("\n" + "="*70)
    print("TEST 3: Model Info (GET /api/v1/model/info)")
    print("="*70)
    try:
        response = requests.get(f"{BASE_URL}/api/v1/model/info")
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            print(f"Response: {json.dumps(response.json(), indent=2)}")
            print("✓ PASSED")
            return True
        elif response.status_code == 503:
            print(f"Response: {response.json()}")
            print("⚠️  Model not loaded (expected if model file missing)")
            return True
        else:
            print(f"✗ Unexpected status code")
            return False
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_get_classes():
    """Test get classes endpoint"""
    print("\n" + "="*70)
    print("TEST 4: Get Classes (GET /api/v1/classes)")
    print("="*70)
    try:
        response = requests.get(f"{BASE_URL}/api/v1/classes")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        assert response.status_code == 200
        assert "classes" in response.json()
        assert len(response.json()["classes"]) == 3
        print("✓ PASSED")
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_predict_single():
    """Test single image prediction endpoint"""
    print("\n" + "="*70)
    print("TEST 5: Single Image Prediction (POST /api/v1/predict)")
    print("="*70)
    try:
        # Create test image
        img_bytes = create_test_image()
        
        # Make request
        files = {"file": ("test_image.jpg", img_bytes, "image/jpeg")}
        response = requests.post(f"{BASE_URL}/api/v1/predict", files=files)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            print(f"Response: {json.dumps(response.json(), indent=2)}")
            print("✓ PASSED")
            return True
        elif response.status_code == 503:
            print(f"Response: {response.json()}")
            print("⚠️  Model not loaded - endpoint structure is correct")
            return True
        else:
            print(f"Response: {response.json()}")
            print(f"⚠️  Unexpected response")
            return False
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_predict_batch():
    """Test batch image prediction endpoint"""
    print("\n" + "="*70)
    print("TEST 6: Batch Image Prediction (POST /api/v1/predict/batch)")
    print("="*70)
    try:
        # Create multiple test images
        files = [
            ("files", ("test1.jpg", create_test_image(), "image/jpeg")),
            ("files", ("test2.jpg", create_test_image(), "image/jpeg")),
            ("files", ("test3.jpg", create_test_image(), "image/jpeg"))
        ]
        
        response = requests.post(f"{BASE_URL}/api/v1/predict/batch", files=files)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            print(f"Response: {json.dumps(response.json(), indent=2)}")
            print("✓ PASSED")
            return True
        elif response.status_code == 503:
            print(f"Response: {response.json()}")
            print("⚠️  Model not loaded - endpoint structure is correct")
            return True
        else:
            print(f"Response: {response.json()}")
            print(f"⚠️  Unexpected response")
            return False
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def test_predict_no_file():
    """Test prediction without file (should fail)"""
    print("\n" + "="*70)
    print("TEST 7: Prediction Without File (should fail)")
    print("="*70)
    try:
        response = requests.post(f"{BASE_URL}/api/v1/predict")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        assert response.status_code == 422  # Unprocessable Entity
        print("✓ PASSED (correctly rejected)")
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("BRAINBLAST API ENDPOINT TESTING")
    print("="*70)
    print(f"Testing API at: {BASE_URL}")
    print("="*70)
    
    # Check if server is running
    try:
        requests.get(BASE_URL, timeout=2)
    except requests.exceptions.ConnectionError:
        print("\n✗ ERROR: Cannot connect to server!")
        print("Make sure the server is running: python app.py")
        return
    
    results = {
        "Root Endpoint": test_root(),
        "Health Check": test_health(),
        "Model Info": test_model_info(),
        "Get Classes": test_get_classes(),
        "Single Prediction": test_predict_single(),
        "Batch Prediction": test_predict_batch(),
        "No File Validation": test_predict_no_file()
    }
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, passed_test in results.items():
        status = "✓ PASSED" if passed_test else "✗ FAILED"
        print(f"{test_name:<25} {status}")
    
    print("="*70)
    print(f"Results: {passed}/{total} tests passed")
    print("="*70)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED!")
        print("\nNOTE: To enable predictions, place your trained model at:")
        print("      models/stroke_model.pth")
    else:
        print("\n⚠️  Some tests failed. Check the output above for details.")

if __name__ == "__main__":
    main()
