"""
Optimized EfficientNet-B4 Model
Simplified architecture for faster training
"""
import torch
import torch.nn as nn
try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("⚠️  timm not available. Install with: pip install timm")

import config_efficientnet as config


class EfficientNetStrokeClassifier(nn.Module):
    """
    Simplified EfficientNet-B4 for faster training
    Similar architecture to DenseNet/ResNeXt for consistency
    """
    def __init__(self, num_classes=3, pretrained=True, dropout=0.5):
        super(EfficientNetStrokeClassifier, self).__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm library required. Install with: pip install timm")
        
        # Load EfficientNet-B4 backbone (19M params - between DenseNet and ResNeXt)
        self.backbone = timm.create_model(
            config.MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
            global_pool=''  # Remove global pooling
        )
        
        # Get number of features
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            num_features = features.shape[1]
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Simplified classifier (like DenseNet/ResNeXt)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_features, config.EMBEDDING_DIM),
            nn.BatchNorm1d(config.EMBEDDING_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(config.EMBEDDING_DIM, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize custom layers"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        
        # Global pooling
        features = self.global_pool(features)
        
        # Classify
        output = self.classifier(features)
        
        return output


def create_efficientnet_model(num_classes=3, device='cuda'):
    """Create and initialize EfficientNet model"""
    print("\n" + "=" * 70)
    print("CREATING EFFICIENTNET-B4 MODEL")
    print("=" * 70)
    
    model = EfficientNetStrokeClassifier(
        num_classes=num_classes,
        pretrained=config.PRETRAINED,
        dropout=config.DROPOUT
    )
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✓ Model created successfully")
    print(f"  ├─ Architecture: EfficientNet-B4")
    print(f"  ├─ Number of classes: {num_classes}")
    print(f"  ├─ Total parameters: {total_params:,}")
    print(f"  ├─ Trainable parameters: {trainable_params:,}")
    print(f"  ├─ Embedding dimension: {config.EMBEDDING_DIM}")
    print(f"  ├─ Dropout: {config.DROPOUT}")
    print(f"  └─ Device: {device}")
    print("=" * 70)
    
    return model


if __name__ == "__main__":
    # Test model creation
    print("Testing EfficientNet model creation...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_efficientnet_model(num_classes=3, device=device)
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)
    
    print(f"\n✓ Forward pass test successful:")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected: torch.Size([2, 3])")
    
    assert output.shape == (2, 3), "Output shape mismatch!"
    print("\n✅ Model test passed!")
