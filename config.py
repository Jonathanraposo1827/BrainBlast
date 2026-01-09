"""
Backend Configuration
"""
import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent

# Model configuration
MODEL_PATH = BASE_DIR / "models" / "stroke_model.pth"
MODEL_TYPE = "efficientnet"  # Options: densenet, resnext, efficientnet

# Upload configuration
UPLOAD_FOLDER = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'dicom'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# Image preprocessing
IMAGE_SIZE = (224, 224)

# Model classes
CLASS_NAMES = ['NonStroke', 'Ischemic', 'Hemorrhagic']
NUM_CLASSES = 3

# API settings
API_VERSION = "v1"
API_TITLE = "Stroke Detection API"
API_DESCRIPTION = "AI-powered stroke detection from brain CT scans"

# Device configuration (auto-detect)
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Batch processing limits
MAX_BATCH_SIZE = 50  # Maximum images in a batch request

# Create necessary directories
UPLOAD_FOLDER.mkdir(exist_ok=True)
(BASE_DIR / "models").mkdir(exist_ok=True)
