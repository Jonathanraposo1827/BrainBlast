# Stroke Detection Backend API

AI-powered REST API for stroke detection from brain CT scans.

## Features

- **Single Image Prediction**: Upload one brain scan for instant analysis
- **Batch Processing**: Upload multiple images at once
- **3-Class Classification**: NonStroke, Ischemic, Hemorrhagic
- **DICOM Support**: Accepts medical DICOM files
- **RESTful API**: Standard HTTP endpoints
- **CORS Enabled**: Works with any frontend

## API Endpoints

### 1. Root
```
GET /
```
Returns API information and status.

### 2. Health Check
```
GET /health
```
Returns server health status.

### 3. Single Image Prediction
```
POST /api/v1/predict
```
**Body**: `multipart/form-data` with `file` field

**Response**:
```json
{
  "success": true,
  "data": {
    "prediction": "Hemorrhagic",
    "predicted_class_id": 2,
    "confidence": 0.994,
    "probabilities": {
      "NonStroke": 0.002,
      "Ischemic": 0.004,
      "Hemorrhagic": 0.994
    },
    "filename": "scan.jpg",
    "timestamp": "2026-01-09T12:00:00",
    "model_type": "efficientnet"
  }
}
```

### 4. Batch Image Prediction
```
POST /api/v1/predict/batch
```
**Body**: `multipart/form-data` with multiple `files` fields

**Response**:
```json
{
  "success": true,
  "total_files": 5,
  "processed": 5,
  "failed": 0,
  "results": [
    {
      "filename": "scan1.jpg",
      "success": true,
      "data": { ... }
    }
  ]
}
```

### 5. Model Information
```
GET /api/v1/model/info
```
Returns loaded model details.

### 6. Get Classes
```
GET /api/v1/classes
```
Returns available prediction classes.

## Installation & Setup

### 1. Install Dependencies
```bash
cd backend
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
```

### 2. Copy Model Files
```bash
# Copy model architecture files
Copy-Item ..\model_efficientnet.py -Destination .
Copy-Item ..\model_densenet.py -Destination .
Copy-Item ..\model_resnext.py -Destination .

# Copy trained model checkpoint
Copy-Item ..\models_efficientnet\efficientnet_best.pth -Destination models\stroke_model.pth
```

### 3. Run the Server
```bash
python app.py
```

Server will start at: `http://localhost:8000`

### 4. View Interactive API Docs
Open in browser: `http://localhost:8000/docs`

## Testing

Run automated tests:
```bash
python tests\test_api.py
```

Or with pytest:
```bash
pytest tests/
```

## Configuration

Edit `config.py` to change:
- `MODEL_TYPE`: Switch between 'efficientnet', 'densenet', 'resnext'
- `MAX_BATCH_SIZE`: Maximum images in batch requests
- `DEVICE`: Force 'cpu' or 'cuda'

## For Frontend Developers

### Base URL
```
http://localhost:8000
```

### Interactive Documentation
```
http://localhost:8000/docs
```

### Example Usage (JavaScript)
```javascript
// Single image prediction
const formData = new FormData();
formData.append('file', imageFile);

const response = await fetch('http://localhost:8000/api/v1/predict', {
  method: 'POST',
  body: formData
});

const result = await response.json();
console.log(result.data.prediction); // "Hemorrhagic"
console.log(result.data.confidence); // 0.994
```

### Example Usage (cURL)
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@brain_scan.jpg"
```

## Support

For issues or questions, check server logs or contact the development team.
