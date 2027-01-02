
import os
import pandas as pd
import tensorflow as tf

from app.preprocessing import preprocess_image


# Chemins des fichiers
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Version du modèle utilisé par l'API
MODEL_VERSION = "1.0.0"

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

    # Prétraitement centralisé
    processed_image = preprocess_image(image)

    # Prédiction
    predictions = model(processed_image, training=False).numpy()[0]

    class_id = int(predictions.argmax())
    confidence = float(predictions[class_id])

    return {
        "class_id": class_id,
        "class_name": labels[class_id],
        "confidence": round(confidence * 100, 2),
        "model_version": MODEL_VERSION
    }
