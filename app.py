"""
Stroke Detection Backend API
FastAPI-based REST API for stroke detection from brain CT scans
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List
import uvicorn
from datetime import datetime
import config
from utils.image_preprocessing import load_image, preprocess_image, validate_image
from utils.model_loader import load_model, predict, predict_batch
import sys
from pathlib import Path

# Add parent directory to path to import model architectures
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Initialize FastAPI app
app = FastAPI(
    title=config.API_TITLE,
    description=config.API_DESCRIPTION,
    version=config.API_VERSION
)

# CORS middleware (allow frontend to access API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
model = None


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global model
    try:
        model = load_model()
        print("=" * 70)
        print("✓ STROKE DETECTION API READY")
        print("=" * 70)
        print(f"Model: {config.MODEL_TYPE}")
        print(f"Device: {config.DEVICE}")
        print(f"Classes: {', '.join(config.CLASS_NAMES)}")
        print("=" * 70)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("API will not be able to process predictions.")


@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "name": config.API_TITLE,
        "version": config.API_VERSION,
        "status": "active",
        "model_loaded": model is not None,
        "device": config.DEVICE,
        "model_type": config.MODEL_TYPE,
        "classes": config.CLASS_NAMES
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model is not None,
        "device": config.DEVICE
    }


@app.post("/api/v1/predict")
async def predict_single(file: UploadFile = File(...)):
    """
    Predict stroke type from a single brain CT scan image
    
    Args:
        file: Uploaded image file (JPEG, PNG, or DICOM)
        
    Returns:
        JSON with prediction results
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")
    
    try:
        # Read file
        file_bytes = await file.read()
        
        # Validate image
        is_valid, error_msg = validate_image(file_bytes, file.filename)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Load and preprocess image
        image_array = load_image(file_bytes, file.filename)
        image_tensor = preprocess_image(image_array)
        
        # Make prediction with heatmap
        result = predict(model, image_tensor, original_image=image_array)
        
        # Add metadata
        result['filename'] = file.filename
        result['timestamp'] = datetime.now().isoformat()
        result['model_type'] = config.MODEL_TYPE
        
        return JSONResponse(content={
            "success": True,
            "data": result
        })
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/api/v1/predict/batch")
async def predict_batch_endpoint(files: List[UploadFile] = File(...)):
    """
    Predict stroke type from multiple brain CT scan images
    
    Args:
        files: List of uploaded image files
        
    Returns:
        JSON with prediction results for each image
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")
    
    if len(files) > config.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Maximum batch size: {config.MAX_BATCH_SIZE}"
        )
    
    try:
        results = []
        image_tensors = []
        original_images = []
        filenames = []
        
        # Process all images
        for file in files:
            try:
                # Read file
                file_bytes = await file.read()
                
                # Validate image
                is_valid, error_msg = validate_image(file_bytes, file.filename)
                if not is_valid:
                    results.append({
                        "filename": file.filename,
                        "success": False,
                        "error": error_msg
                    })
                    continue
                
                # Load and preprocess image
                image_array = load_image(file_bytes, file.filename)
                image_tensor = preprocess_image(image_array)
                
                original_images.append(image_array)
                image_tensors.append(image_tensor)
                filenames.append(file.filename)
                
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": str(e)
                })
        
        # Make batch predictions
        if image_tensors:
            predictions = predict_batch(model, image_tensors, original_images=original_images)
            
            for filename, pred_result in zip(filenames, predictions):
                pred_result['filename'] = filename
                pred_result['timestamp'] = datetime.now().isoformat()
                pred_result['model_type'] = config.MODEL_TYPE
                results.append({
                    "filename": filename,
                    "success": True,
                    "data": pred_result
                })
        
        return JSONResponse(content={
            "success": True,
            "total_files": len(files),
            "processed": len([r for r in results if r.get('success')]),
            "failed": len([r for r in results if not r.get('success')]),
            "results": results
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/api/v1/model/info")
async def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": config.MODEL_TYPE,
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
        "input_size": config.IMAGE_SIZE,
        "device": config.DEVICE,
        "model_path": str(config.MODEL_PATH)
    }


@app.get("/api/v1/classes")
async def get_classes():
    """Get list of prediction classes"""
    return {
        "classes": config.CLASS_NAMES,
        "num_classes": config.NUM_CLASSES
    }


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("STARTING STROKE DETECTION API SERVER")
    print("=" * 70)
    print(f"Model: {config.MODEL_TYPE}")
    print(f"Device: {config.DEVICE}")
    print("=" * 70)
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
