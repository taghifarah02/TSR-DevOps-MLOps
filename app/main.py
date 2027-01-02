
import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.predict import predict_image, MODEL_VERSION, model, labels
from app.database import get_db
from app.models import Prediction


app = FastAPI(
    title="Traffic Sign Recognition API",
    description="API de reconnaissance des panneaux de signalisation",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:8080"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "TSR API is running"
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    contents = await file.read()

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    result = predict_image(image)

    prediction_record = Prediction(
        class_id=result["class_id"],
        class_name=result["class_name"],
        confidence=result["confidence"],
        model_version=result["model_version"]
    )

    try:
        db.add(prediction_record)
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to save prediction in database."
        )

    return {
        "filename": file.filename,
        "prediction": result
    }


@app.get("/model-card")
def model_card():
    return {
        "model_name": "Traffic Sign Recognition CNN",
        "model_version": MODEL_VERSION,
        "framework": "TensorFlow / Keras",
        "model_file": "tsr_model.h5",
        "dataset": "GTSRB",
        "number_of_classes": len(labels),
        "input_shape": list(model.input_shape[1:]),
        "output_shape": list(model.output_shape[1:]),
        "architecture": {
            "type": "Convolutional Neural Network (CNN)",
            "convolutional_layers": 4,
            "pooling_layers": 2,
            "dense_layers": 2,
            "dropout_rate": 0.5,
            "output_activation": "softmax"
        },
        "preprocessing": [
            "BGR to grayscale",
            "Resize to 32x32",
            "Histogram equalization",
            "Normalization to [0, 1]"
        ],
        "evaluation": {
            "test_samples": 12630,
            "accuracy": 0.9759,
            "precision_macro": 0.9671,
            "recall_macro": 0.9713,
            "f1_macro": 0.9688,
            "f1_weighted": 0.9758
        }
    }
