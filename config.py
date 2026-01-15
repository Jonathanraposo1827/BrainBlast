"""
Backend Configuration
Central configuration for the Stroke Detection API
"""
import os
from pathlib import Path

# ============================================================================
# BASE CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
# To use your own model:
# 1. Place model file in models/ directory
# 2. Update MODEL_PATH with your filename
# 3. Set MODEL_TYPE to match your architecture
MODEL_PATH = BASE_DIR / "models" / "efficientnet_best.pth"  # Change filename here
MODEL_TYPE = "efficientnet"  # Options: densenet, resnext, efficientnet

# ============================================================================
# UPLOAD CONFIGURATION
# ============================================================================
UPLOAD_FOLDER = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'dicom'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# ============================================================================
# IMAGE PREPROCESSING
# ============================================================================
IMAGE_SIZE = (224, 224)  # Model input size

# ============================================================================
# MODEL CLASSES
# ============================================================================
CLASS_NAMES = ['NonStroke', 'Ischemic', 'Hemorrhagic']
NUM_CLASSES = 3

# ============================================================================
# API SETTINGS
# ============================================================================
API_VERSION = "v1"
API_TITLE = "Stroke Detection API"
API_DESCRIPTION = "AI-powered stroke detection from brain CT scans"

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ============================================================================
# BATCH PROCESSING
# ============================================================================
MAX_BATCH_SIZE = 50  # Maximum images in a batch request

# ============================================================================
# DIRECTORY INITIALIZATION
# ============================================================================
UPLOAD_FOLDER.mkdir(exist_ok=True)
(BASE_DIR / "models").mkdir(exist_ok=True)
