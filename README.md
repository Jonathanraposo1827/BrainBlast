# BrainBlast - Stroke Detection API

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-red.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

> AI-powered REST API for automated stroke detection from brain CT scans using deep learning.

## 🎯 Overview

BrainBlast is a production-ready FastAPI backend that classifies brain CT scans into three categories:
- **NonStroke**: Healthy brain tissue
- **Ischemic Stroke**: Blood clot-related stroke
- **Hemorrhagic Stroke**: Bleeding-related stroke

**Key Features:**
- ✅ Single & batch image prediction
- ✅ DICOM medical image format support
- ✅ Swap models without code changes
- ✅ RESTful API with automatic documentation
- ✅ CORS enabled for frontend integration

---

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- pip package manager
- 8GB+ RAM (16GB recommended)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Jonathanraposo1827/BrainBlast.git
cd BrainBlast

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place your trained model
# Copy your model to: models/stroke_model.pth
# See models/README.md for details

# 5. Run the server
python app.py
```

Server will start at: **http://localhost:8000**

---

## 📁 Project Structure

```
BrainBlast/
│
├── app.py                      # FastAPI application entry point
├── config.py                   # Central configuration (edit model path here)
├── requirements.txt            # Python dependencies
│
├── models/                     # Model storage
│   ├── README.md              # Model setup instructions
│   └── stroke_model.pth       # Your trained model (add this)
│
├── utils/                      # Core utilities
│   ├── model_loader.py        # Model loading & inference logic
│   └── image_preprocessing.py # Image preprocessing pipeline
│
├── model_*.py                  # Model architectures (DenseNet, ResNeXt, EfficientNet)
├── config_*.py                # Architecture-specific configs
│
├── uploads/                    # Temporary upload storage
├── tests/                      # API tests
└── test_endpoints.py          # Standalone endpoint tester
```

---

## 🔧 Configuration

### Using Your Own Model

**Step 1:** Place your trained PyTorch model in `models/`

**Step 2:** Edit [`config.py`](config.py) lines 19-20:

```python
MODEL_PATH = BASE_DIR / "models" / "your_model_name.pth"  # Change this
MODEL_TYPE = "efficientnet"  # Options: efficientnet, densenet, resnext
```

**Step 3:** If using custom embedding dimension, edit the architecture config:
- EfficientNet: [`config_efficientnet.py`](config_efficientnet.py) line 8
- DenseNet: `config_densenet.py` (create if needed)
- ResNeXt: `config_resnext.py` (create if needed)

```python
EMBEDDING_DIM = 512  # Must match your trained model
```

**Step 4:** Restart the server

```bash
python app.py
```

✅ **No other code changes required!**

---

## 📡 API Endpoints

### Base URL
```
http://localhost:8000
```

### Interactive Documentation
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Endpoints Overview

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API status & info |
| GET | `/health` | Health check |
| GET | `/api/v1/model/info` | Model details |
| GET | `/api/v1/classes` | Classification classes |
| POST | `/api/v1/predict` | Single image prediction |
| POST | `/api/v1/predict/batch` | Batch predictions |

### Example: Single Image Prediction

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@brain_scan.jpg"
```

**Response:**
```json
{
  "success": true,
  "data": {
    "prediction": "Ischemic",
    "predicted_class_id": 1,
    "confidence": 0.968,
    "probabilities": {
      "NonStroke": 0.002,
      "Ischemic": 0.968,
      "Hemorrhagic": 0.030
    },
    "filename": "brain_scan.jpg",
    "timestamp": "2026-01-15T12:34:56.789",
    "model_type": "efficientnet"
  }
}
```

### Example: Batch Prediction

```python
import requests

files = [
    ('files', open('scan1.jpg', 'rb')),
    ('files', open('scan2.jpg', 'rb')),
    ('files', open('scan3.jpg', 'rb'))
]

response = requests.post('http://localhost:8000/api/v1/predict/batch', files=files)
print(response.json())
```

---

## 🧪 Testing

### Run Automated Tests

```bash
# Test all endpoints
python test_endpoints.py

# Run pytest suite
pytest tests/test_api.py -v
```

### Manual Testing

```bash
# Check server health
curl http://localhost:8000/health

# Get model info
curl http://localhost:8000/api/v1/model/info

# Test prediction
curl -X POST -F "file=@test_image.jpg" http://localhost:8000/api/v1/predict
```

---

## 🧠 Supported Model Architectures

### EfficientNet-B4 (Default)
- **Parameters**: ~18.4M
- **Accuracy**: Best overall performance
- **Config**: [`config_efficientnet.py`](config_efficientnet.py)

### DenseNet-121
- **Parameters**: ~7.9M
- **Accuracy**: Good with fewer parameters
- **Config**: `config_densenet.py`

### ResNeXt-50
- **Parameters**: ~25M
- **Accuracy**: High capacity model
- **Config**: `config_resnext.py`

**To switch architectures:** Edit `MODEL_TYPE` in [`config.py`](config.py)

---

## 🐛 Troubleshooting

### Error: "Model not found"

**Solution:**
1. Verify model file exists: `ls models/`
2. Check filename matches `MODEL_PATH` in [`config.py`](config.py)
3. Ensure file extension is `.pth` or `.pt`

### Error: "Size mismatch for classifier"

**Cause:** Model trained with different embedding dimension

**Solution:** Update the architecture config file:
```python
# In config_efficientnet.py (or your architecture)
EMBEDDING_DIM = 512  # Change to match your trained model
```

### Error: "ModuleNotFoundError"

**Solution:**
```bash
# Reinstall dependencies
pip install -r requirements.txt
```

### Error: "numpy.core.multiarray failed to import"

**Solution:**
```bash
# Downgrade numpy for OpenCV compatibility
pip install "numpy<2.0"
```

### Model Loads but Predictions Wrong

**Check:**
1. Image preprocessing matches training pipeline
2. Class order: `['NonStroke', 'Ischemic', 'Hemorrhagic']`
3. Input size: 224x224 pixels
4. Normalization: ImageNet mean/std

---

## 📊 Model Requirements

### Input Specifications
- **Format**: JPEG, PNG, DICOM (.dcm)
- **Size**: 224 x 224 pixels (auto-resized)
- **Channels**: 3 (RGB)
- **Normalization**: ImageNet
  - Mean: `[0.485, 0.456, 0.406]`
  - Std: `[0.229, 0.224, 0.225]`

### Model File Structure
```python
{
    'model_state_dict': <state_dict>,  # Required
    'best_val_f1': 0.968,              # Optional metadata
    'epoch': 100                       # Optional metadata
}
```

---

## 🔒 Production Deployment

### Environment Variables

Create `.env` file:
```bash
API_HOST=0.0.0.0
API_PORT=8000
MODEL_PATH=models/stroke_model.pth
MODEL_TYPE=efficientnet
DEVICE=cuda  # or cpu
```

### Docker Deployment

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# Build and run
docker build -t brainblast .
docker run -p 8000:8000 brainblast
```

---

## 📚 File Responsibilities

| File | Purpose |
|------|---------|
| `app.py` | FastAPI application, route definitions |
| `config.py` | Central configuration, **edit for model path** |
| `utils/model_loader.py` | Model loading & inference logic |
| `utils/image_preprocessing.py` | Image preprocessing pipeline |
| `model_*.py` | PyTorch model architectures |
| `config_*.py` | Architecture-specific hyperparameters |
| `test_endpoints.py` | Standalone API tester |

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

## 👤 Author

**Jonathan Raposo**
- GitHub: [@Jonathanraposo1827](https://github.com/Jonathanraposo1827)

---

## 🙏 Acknowledgments

- FastAPI for the excellent web framework
- PyTorch for deep learning capabilities
- timm library for pretrained models

---

## 📞 Support

**Issues?** [Open an issue](https://github.com/Jonathanraposo1827/BrainBlast/issues)

**Questions?** Check the [models/README.md](models/README.md) for detailed model setup

---

**⭐ Star this repo if you find it useful!**
