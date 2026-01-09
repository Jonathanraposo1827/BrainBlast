"""
ResNeXt-101 Model Architecture for Stroke Classification
Multi-class: NonStroke | Ischemic | Hemorrhagic
"""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNeXt101_32X8D_Weights, ResNeXt101_64X4D_Weights

import config_resnext as config


class ResNeXtStrokeClassifier(nn.Module):
    """
    ResNeXt-101 based stroke classifier
    Architecture: ResNeXt-101 backbone + Custom classifier head
    """
    
    def __init__(self, num_classes=3, pretrained=True, dropout=0.5, 
                 use_extra_fc=True, fc_hidden_size=512, variant='resnext101_32x8d'):
        super(ResNeXtStrokeClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.variant = variant
        
        # Load ResNeXt-101 backbone
        if variant == 'resnext101_32x8d':
            if pretrained:
                weights = ResNeXt101_32X8D_Weights.IMAGENET1K_V2
                self.backbone = models.resnext101_32x8d(weights=weights)
            else:
                self.backbone = models.resnext101_32x8d(weights=None)
            in_features = 2048
        elif variant == 'resnext101_64x4d':
            if pretrained:
                weights = ResNeXt101_64X4D_Weights.IMAGENET1K_V1
                self.backbone = models.resnext101_64x4d(weights=weights)
            else:
                self.backbone = models.resnext101_64x4d(weights=None)
            in_features = 2048
        else:
            raise ValueError(f"Unknown ResNeXt variant: {variant}")
        
        # Remove original classifier
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Custom classifier head
        if use_extra_fc:
            # Two-layer classifier with dropout
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_features, fc_hidden_size),
                nn.BatchNorm1d(fc_hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(fc_hidden_size, num_classes)
            )
        else:
            # Simple single-layer classifier
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
    
    def forward(self, x):
        # Extract features with ResNeXt backbone
        features = self.backbone(x)
        
        # Global pooling
        features = self.global_pool(features)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def get_feature_maps(self, x):
        """Extract feature maps for visualization/explainability"""
        with torch.no_grad():
            features = self.backbone(x)
            return features


def create_resnext_model(num_classes=3, device='cuda', freeze_backbone=False):
    """
    Factory function to create ResNeXt-101 model with configuration
    
    Args:
        num_classes: Number of output classes
        device: 'cuda' or 'cpu'
        freeze_backbone: If True, freeze backbone weights (only train classifier)
    
    Returns:
        model: ResNeXt model on specified device
    """
    print("\n" + "=" * 70)
    print("CREATING RESNEXT-101 MODEL")
    print("=" * 70)
    
    model = ResNeXtStrokeClassifier(
        num_classes=num_classes,
        pretrained=config.PRETRAINED,
        dropout=config.DROPOUT,
        use_extra_fc=config.USE_EXTRA_FC,
        fc_hidden_size=config.FC_HIDDEN_SIZE,
        variant=config.RESNEXT_VARIANT
    )
    
    # Freeze backbone if specified (transfer learning)
    if freeze_backbone:
        print("  ├─ Freezing backbone weights (transfer learning mode)")
        for param in model.backbone.parameters():
            param.requires_grad = False
    else:
        print("  ├─ Fine-tuning all layers")
    
    # Move to device
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  ├─ Variant: {config.RESNEXT_VARIANT}")
    print(f"  ├─ Pretrained: {config.PRETRAINED}")
    print(f"  ├─ Total Parameters: {total_params:,}")
    print(f"  ├─ Trainable Parameters: {trainable_params:,}")
    print(f"  ├─ Dropout: {config.DROPOUT}")
    print(f"  └─ Classes: {num_classes}")
    print("=" * 70)
    
    return model


def test_model():
    """Test model architecture"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on device: {device}")
    
    model = create_resnext_model(num_classes=3, device=device)
    
    # Test forward pass
    batch_size = 2
    dummy_input = torch.randn(batch_size, 3, 224, 224).to(device)
    
    print("\n" + "=" * 70)
    print("FORWARD PASS TEST")
    print("=" * 70)
    print(f"Input shape: {dummy_input.shape}")
    
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Output shape: {output.shape}")
        print(f"Output sample:\n{output}")
        
        # Test softmax probabilities
        probs = torch.softmax(output, dim=1)
        print(f"\nSoftmax probabilities:\n{probs}")
        print(f"Sum of probabilities: {probs.sum(dim=1)}")
    
    print("=" * 70)
    print("✓ Model test successful!")
    
    return model


if __name__ == "__main__":
    test_model()
