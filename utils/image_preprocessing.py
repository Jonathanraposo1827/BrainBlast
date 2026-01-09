"""
Image Preprocessing Utilities
"""
import cv2
import numpy as np
import torch
from PIL import Image
from io import BytesIO
import config

# Try to import pydicom
try:
    import pydicom
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False


def load_image(file_bytes, filename):
    """
    Load image from bytes (supports JPEG, PNG, DICOM)
    
    Args:
        file_bytes: Image file bytes
        filename: Original filename
        
    Returns:
        numpy array: RGB image
    """
    # Check if DICOM
    if filename.lower().endswith(('.dcm', '.dicom')):
        if not DICOM_AVAILABLE:
            raise ValueError("DICOM support not available. Install pydicom: pip install pydicom")
        
        # Load DICOM
        dcm = pydicom.dcmread(BytesIO(file_bytes))
        img_array = dcm.pixel_array.astype(np.float32)
        
        # Normalize
        img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
        img_array = (img_array * 255).astype(np.uint8)
        
        # Convert to RGB
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    else:
        # Load regular image (JPEG, PNG)
        image = Image.open(BytesIO(file_bytes)).convert('RGB')
        img_array = np.array(image)
    
    return img_array


def preprocess_image(image_array):
    """
    Preprocess image for model inference
    
    Args:
        image_array: numpy array (H, W, 3) - RGB image
        
    Returns:
        torch.Tensor: Preprocessed image tensor (1, 3, 224, 224)
    """
    # Convert to RGB if needed
    if len(image_array.shape) == 2:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
    elif image_array.shape[2] == 4:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
    
    # Resize
    resized = cv2.resize(image_array, config.IMAGE_SIZE)
    
    # Convert to float32 and normalize to [0, 1]
    img_float = resized.astype(np.float32) / 255.0
    
    # Normalize with ImageNet mean and std
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    normalized = (img_float - mean) / std
    
    # Convert to tensor (C, H, W)
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).float()
    
    # Add batch dimension (1, C, H, W)
    tensor = tensor.unsqueeze(0)
    
    return tensor


def validate_image(file_bytes, filename):
    """
    Validate image file
    
    Args:
        file_bytes: Image file bytes
        filename: Original filename
        
    Returns:
        tuple: (is_valid, error_message)
    """
    # Check file size
    if len(file_bytes) > config.MAX_FILE_SIZE:
        return False, f"File too large. Maximum size: {config.MAX_FILE_SIZE / (1024*1024):.1f}MB"
    
    # Check extension
    ext = filename.lower().split('.')[-1]
    if ext not in config.ALLOWED_EXTENSIONS:
        return False, f"Invalid file type. Allowed: {', '.join(config.ALLOWED_EXTENSIONS)}"
    
    # Try to load image
    try:
        img_array = load_image(file_bytes, filename)
        if img_array is None or img_array.size == 0:
            return False, "Invalid or corrupted image file"
        return True, None
    except Exception as e:
        return False, f"Error loading image: {str(e)}"
