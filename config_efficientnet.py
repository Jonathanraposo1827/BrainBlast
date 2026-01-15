"""
EfficientNet Model Configuration
"""

# Model architecture
MODEL_NAME = 'efficientnet_b4'
PRETRAINED = True

# Classifier settings
EMBEDDING_DIM = 512
DROPOUT = 0.5

# Training settings (for reference)
NUM_CLASSES = 3
CLASS_NAMES = ['NonStroke', 'Ischemic', 'Hemorrhagic']
