"""
Model Loading and Inference Utilities
"""
import torch
import torch.nn.functional as F
import config
from pathlib import Path
from .gradcam import generate_heatmap_image


def load_model(model_path=None):
    """
    Load trained stroke detection model
    
    Args:
        model_path: Path to model checkpoint (uses config.MODEL_PATH if None)
        
    Returns:
        torch.nn.Module: Loaded model in eval mode
    """
    if model_path is None:
        model_path = config.MODEL_PATH
    
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Please copy your trained model to backend/models/stroke_model.pth"
        )
    
    print(f"Loading model from {model_path}...")
    
    # Load model architecture based on MODEL_TYPE
    if config.MODEL_TYPE == "densenet":
        from model_densenet import create_densenet_model
        model = create_densenet_model(num_classes=config.NUM_CLASSES, device=config.DEVICE)
    elif config.MODEL_TYPE == "resnext":
        from model_resnext import create_resnext_model
        model = create_resnext_model(num_classes=config.NUM_CLASSES, device=config.DEVICE)
    elif config.MODEL_TYPE == "efficientnet":
        from model_efficientnet import create_efficientnet_model
        model = create_efficientnet_model(num_classes=config.NUM_CLASSES, device=config.DEVICE)
    else:
        raise ValueError(f"Unknown model type: {config.MODEL_TYPE}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=False)
    
    # Load state dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Model loaded successfully (F1: {checkpoint.get('best_val_f1', 'N/A')})")
    else:
        model.load_state_dict(checkpoint)
        print("✓ Model loaded successfully")
    
    # Set to evaluation mode
    model.eval()
    
    return model


def predict(model, image_tensor, original_image=None, generate_heatmap=True):
    """
    Make prediction on preprocessed image
    
    Args:
        model: Loaded PyTorch model
        image_tensor: Preprocessed image tensor (1, 3, 224, 224)
        original_image: Original image (numpy array or PIL Image) for heatmap overlay
        generate_heatmap: Whether to generate Grad-CAM heatmap
        
    Returns:
        dict: Prediction results with optional heatmap
    """
    device = torch.device(config.DEVICE)
    image_tensor = image_tensor.to(device)
    
    # Inference
    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = F.softmax(logits, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item()
    
    # Format results
    result = {
        'prediction': config.CLASS_NAMES[predicted_class],
        'predicted_class_id': predicted_class,
        'confidence': float(confidence),
        'probabilities': {
            config.CLASS_NAMES[i]: float(probabilities[i])
            for i in range(config.NUM_CLASSES)
        }
    }
    
    # Generate heatmap if requested and original image provided
    if generate_heatmap and original_image is not None:
        try:
            heatmap_base64, overlaid_base64 = generate_heatmap_image(
                model, 
                image_tensor, 
                original_image, 
                config.MODEL_TYPE,
                predicted_class
            )
            result['heatmap'] = heatmap_base64
            result['heatmap_overlay'] = overlaid_base64
        except Exception as e:
            print(f"Warning: Could not generate heatmap: {e}")
            result['heatmap'] = None
            result['heatmap_overlay'] = None
    
    return result


def predict_batch(model, image_tensors, original_images=None, generate_heatmap=True):
    """
    Make predictions on batch of images
    
    Args:
        model: Loaded PyTorch model
        image_tensors: List of preprocessed image tensors
        original_images: List of original images for heatmap overlay
        generate_heatmap: Whether to generate Grad-CAM heatmaps
        
    Returns:
        list: List of prediction results with optional heatmaps
    """
    device = torch.device(config.DEVICE)
    
    # Stack tensors into batch
    batch_tensor = torch.cat(image_tensors, dim=0).to(device)
    
    # Inference
    with torch.no_grad():
        logits = model(batch_tensor)
        probabilities = F.softmax(logits, dim=1)
        predicted_classes = torch.argmax(probabilities, dim=1)
    
    # Format results
    results = []
    for i in range(len(image_tensors)):
        pred_class = predicted_classes[i].item()
        confidence = probabilities[i][pred_class].item()
        
        result = {
            'prediction': config.CLASS_NAMES[pred_class],
            'predicted_class_id': pred_class,
            'confidence': float(confidence),
            'probabilities': {
                config.CLASS_NAMES[j]: float(probabilities[i][j])
                for j in range(config.NUM_CLASSES)
            }
        }
        
        # Generate heatmap if requested and original images provided
        if generate_heatmap and original_images is not None and i < len(original_images):
            try:
                heatmap_base64, overlaid_base64 = generate_heatmap_image(
                    model,
                    image_tensors[i],
                    original_images[i],
                    config.MODEL_TYPE,
                    pred_class
                )
                result['heatmap'] = heatmap_base64
                result['heatmap_overlay'] = overlaid_base64
            except Exception as e:
                print(f"Warning: Could not generate heatmap for image {i}: {e}")
                result['heatmap'] = None
                result['heatmap_overlay'] = None
        
        results.append(result)
    
    return results
