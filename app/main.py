from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File, HTTPException
import cv2
import numpy as np

from app.predict import predict_image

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
async def predict(file: UploadFile = File(...)):

    # Vérifier le format du fichier
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    # Lire les données de l'image
    contents = await file.read()

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    # Effectuer la prédiction
    result = predict_image(image)

    return {
        "filename": file.filename,
        "prediction": result
    }
