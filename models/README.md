# Models Directory

## Overview
This directory stores your trained PyTorch models for stroke detection.

## Quick Setup

1. **Place your trained model file here**
   - Rename your model to: `stroke_model.pth`
   - Or keep your custom name and update `config.py`

2. **Update config if using custom name**
   - Edit [`config.py`](../config.py) line 9:
   ```python
   MODEL_PATH = BASE_DIR / "models" / "your_model_name.pth"
   ```

3. **Set your model architecture**
   - Edit [`config.py`](../config.py) line 10:
   ```python
   MODEL_TYPE = "efficientnet"  # Options: densenet, resnext, efficientnet
   ```

## Supported Model Architectures

### EfficientNet (Default)
- **Architecture**: EfficientNet-B4
- **Config file**: [`config_efficientnet.py`](../config_efficientnet.py)
- **Parameters**: ~18.4M
- **Embedding dimension**: 512 (must match your trained model)

### DenseNet
- **Architecture**: DenseNet-121
- **Config file**: `config_densenet.py` (create if needed)
- **Model type**: Set `MODEL_TYPE = "densenet"` in `config.py`

### ResNeXt
- **Architecture**: ResNeXt-50
- **Config file**: `config_resnext.py` (create if needed)
- **Model type**: Set `MODEL_TYPE = "resnext"` in `config.py`

## Model Requirements

### File Format
- **Supported**: `.pth`, `.pt` (PyTorch checkpoint)
- **Expected structure**:
  ```python
  {
      'model_state_dict': <state_dict>,  # Required
      'best_val_f1': <float>,            # Optional
      'epoch': <int>                     # Optional
  }
  ```

### Input Specifications
- **Image size**: 224 x 224 pixels
- **Channels**: 3 (RGB)
- **Normalization**: ImageNet mean & std
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]

### Output Classes
1. **NonStroke** (Class 0)
2. **Ischemic** (Class 1)
3. **Hemorrhagic** (Class 2)

## Troubleshooting

### Error: "Model not found"
- Ensure model file exists in `models/` directory
- Check `MODEL_PATH` in [`config.py`](../config.py)
- Verify filename matches exactly (case-sensitive)

### Error: "Size mismatch for classifier"
- Your model was trained with different `EMBEDDING_DIM`
- Update the config file for your architecture:
  - EfficientNet: Edit [`config_efficientnet.py`](../config_efficientnet.py) line 8
  ```python
  EMBEDDING_DIM = 512  # Change to match your model
  ```

### Error: "Unknown model type"
- Verify `MODEL_TYPE` in [`config.py`](../config.py) is one of:
  - `"efficientnet"`
  - `"densenet"`
  - `"resnext"`

## Example: Swapping Models

```bash
# Option 1: Use default name
cp your_trained_model.pth models/stroke_model.pth

# Option 2: Keep custom name
cp efficientnet_best.pth models/
# Then edit config.py:
# MODEL_PATH = BASE_DIR / "models" / "efficientnet_best.pth"

# Restart server
python app.py
```

## Adding New Architecture

1. Create model file: `model_yourarch.py`
2. Create config: `config_yourarch.py`
3. Update [`config.py`](../config.py): `MODEL_TYPE = "yourarch"`
4. Add import in [`utils/model_loader.py`](../utils/model_loader.py)

## File Structure
```
models/
├── README.md              # This file
├── stroke_model.pth       # Your trained model (add this)
└── .gitkeep               # Keeps directory in git
```

> **Note**: Model files are excluded from git (see `.gitignore`). Only model architecture code is version-controlled.
