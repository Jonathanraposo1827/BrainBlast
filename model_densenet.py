"""
DenseNet121 Model with Overfitting Prevention
"""
import torch
import torch.nn as nn
import torchvision.models as models
import config_densenet as config


class DenseNet121StrokeClassifier(nn.Module):
    """
    DenseNet121 with anti-overfitting techniques:
    - Dropout layers
    - Batch normalization
    - Smaller embedding dimension
    """
    
    def __init__(self, num_classes=3, pretrained=True, dropout=0.5):
        super(DenseNet121StrokeClassifier, self).__init__()
        
        # Load pretrained DenseNet121
        self.backbone = models.densenet121(pretrained=pretrained)
        
        # Get number of features from backbone
        num_features = self.backbone.classifier.in_features
        
        # Remove original classifier
        self.backbone.classifier = nn.Identity()
        
        # Custom classifier with overfitting prevention
        self.classifier = nn.Sequential(
            # Feature reduction
            nn.Linear(num_features, config.EMBEDDING_DIM),
            nn.BatchNorm1d(config.EMBEDDING_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            
            # Second layer
            nn.Linear(config.EMBEDDING_DIM, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            
            # Output layer
            nn.Linear(256, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights for custom layers"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract features from backbone
        features = self.backbone(x)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def get_embeddings(self, x):
        """Get embeddings for vector database"""
        features = self.backbone(x)
        # Get embeddings from first layer
        embeddings = self.classifier[0](features)  # Linear layer
        embeddings = self.classifier[1](embeddings)  # BatchNorm
        embeddings = self.classifier[2](embeddings)  # ReLU
        return embeddings


def create_densenet_model(num_classes=3, device='cuda'):
    """Create and initialize DenseNet121 model"""
    print("\n" + "=" * 70)
    print("CREATING DENSENET121 MODEL")
    print("=" * 70)
    
    model = DenseNet121StrokeClassifier(
        num_classes=num_classes,
        pretrained=config.PRETRAINED,
        dropout=config.DROPOUT
    )
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✓ Model created successfully")
    print(f"  ├─ Architecture: DenseNet121")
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
    model = create_densenet_model(num_classes=3, device='cpu')
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"\nTest forward pass:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  ✓ Model working correctly!")
