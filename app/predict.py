
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


# Chemins des fichiers
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "tsr_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "dataset", "labels.csv")


# Chargement du modèle une seule fois
model = tf.keras.models.load_model(MODEL_PATH)


# Chargement des noms des classes
labels_df = pd.read_csv(LABELS_PATH)

labels = dict(
    zip(labels_df["ClassId"], labels_df["Name"])
)


def predict_image(image):
    """
    Reçoit une image OpenCV (BGR) et retourne la classe prédite.
    """

    # Prétraitement identique à l'entraînement
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(gray, (32, 32))

    processed = cv2.equalizeHist(resized)

    normalized = processed.astype("float32") / 255.0

    processed_image = np.expand_dims(normalized, axis=(0, -1))

    # Prédiction
    predictions = model(processed_image, training=False).numpy()[0]

    class_id = int(np.argmax(predictions))
    confidence = float(predictions[class_id])

    return {
        "class_id": class_id,
        "class_name": labels[class_id],
        "confidence": round(confidence * 100, 2)
    }
