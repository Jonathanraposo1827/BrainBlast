"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for Heatmap Generation
Visualizes which regions of the brain scan the model focuses on for predictions
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import io
import base64


class GradCAM:
    """Generate Grad-CAM heatmaps for model predictions"""
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: PyTorch model
            target_layer: Layer to compute gradients (usually last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to capture forward pass activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to capture backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_heatmap(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_tensor: Input image tensor (1, 3, H, W)
            target_class: Class index to compute gradient for (None = predicted class)
            
        Returns:
            numpy.ndarray: Heatmap (H, W) with values in [0, 1]
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        
        # Forward pass
        output = self.model(input_tensor)
        
        # If target_class not specified, use predicted class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        class_score = output[0, target_class]
        class_score.backward()
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Compute weights (global average pooling of gradients)
        weights = torch.mean(gradients, dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU to keep only positive influences
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Convert to numpy
        cam = cam.cpu().numpy()
        
        return cam
    
    def overlay_heatmap_on_image(self, heatmap, original_image, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image
        
        Args:
            heatmap: Grad-CAM heatmap (H, W) in [0, 1]
            original_image: Original image as numpy array (H, W, 3) or PIL Image
            alpha: Transparency of heatmap overlay
            colormap: OpenCV colormap
            
        Returns:
            numpy.ndarray: Overlaid image
        """
        # Convert PIL Image to numpy if needed
        if isinstance(original_image, Image.Image):
            original_image = np.array(original_image)
        
        # Ensure original image is in correct format
        if original_image.dtype == np.float32 or original_image.dtype == np.float64:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Resize heatmap to match original image size
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Convert heatmap to uint8
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay heatmap on original image
        overlaid = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlaid


def get_target_layer(model, model_type):
    """
    Get the target layer for Grad-CAM based on model type
    
    Args:
        model: PyTorch model
        model_type: Model architecture type ('efficientnet', 'densenet', 'resnext')
        
    Returns:
        torch.nn.Module: Target layer for Grad-CAM
    """
    if model_type == "efficientnet":
        # Last convolutional block in EfficientNet backbone
        # Access the last block of the backbone
        if hasattr(model, 'backbone'):
            # Custom EfficientNetStrokeClassifier
            # Get the last convolutional block from timm model
            if hasattr(model.backbone, 'blocks'):
                return model.backbone.blocks[-1]
            elif hasattr(model.backbone, 'conv_head'):
                return model.backbone.conv_head
        else:
            # Standard EfficientNet
            return model.model._conv_head
    elif model_type == "densenet":
        # Last dense block in DenseNet
        if hasattr(model, 'backbone'):
            # Custom DenseNet121StrokeClassifier
            # Access the features from the backbone (which is a torchvision DenseNet)
            if hasattr(model.backbone, 'features'):
                return model.backbone.features.denseblock4
            else:
                # Fallback: try to get last feature layer
                return model.backbone
        else:
            # Standard DenseNet
            return model.features.denseblock4
    elif model_type == "resnext":
        # Last layer in ResNeXt
        if hasattr(model, 'backbone'):
            # Custom model
            return model.backbone.layer4[-1]
        else:
            return model.layer4[-1]
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def generate_heatmap_image(model, image_tensor, original_image, model_type, target_class=None):
    """
    Generate heatmap and overlay it on original image
    
    Args:
        model: PyTorch model
        image_tensor: Preprocessed image tensor (1, 3, H, W)
        original_image: Original image as numpy array or PIL Image
        model_type: Model architecture type
        target_class: Target class for Grad-CAM (None = predicted class)
        
    Returns:
        tuple: (heatmap_base64, overlaid_base64) - Base64 encoded images
    """
    # Get target layer
    target_layer = get_target_layer(model, model_type)
    
    # Create Grad-CAM object
    gradcam = GradCAM(model, target_layer)
    
    # Generate heatmap
    heatmap = gradcam.generate_heatmap(image_tensor, target_class)
    
    # Overlay on original image
    overlaid = gradcam.overlay_heatmap_on_image(heatmap, original_image)
    
    # Convert heatmap to colored image for standalone view
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Resize heatmap to match original image size
    if isinstance(original_image, Image.Image):
        orig_size = original_image.size
    else:
        orig_size = (original_image.shape[1], original_image.shape[0])
    heatmap_colored = cv2.resize(heatmap_colored, orig_size)
    
    # Convert to base64
    heatmap_base64 = image_to_base64(heatmap_colored)
    overlaid_base64 = image_to_base64(overlaid)
    
    return heatmap_base64, overlaid_base64


def image_to_base64(image_array):
    """
    Convert numpy image array to base64 string
    
    Args:
        image_array: Image as numpy array (H, W, 3)
        
    Returns:
        str: Base64 encoded image string
    """
    # Convert to PIL Image
    image = Image.fromarray(image_array.astype(np.uint8))
    
    # Save to buffer
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)
    
    # Encode to base64
    image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    
    return f"data:image/png;base64,{image_base64}"
