import cv2
import numpy as np


def preprocess_image(image):
    """
    Prétraite une image OpenCV BGR pour le modèle TSR.

    Étapes :
    - Vérification de l'image d'entrée
    - Conversion en niveaux de gris
    - Redimensionnement en 32x32
    - Égalisation de l'histogramme
    - Normalisation entre 0 et 1
    - Ajout des dimensions batch et canal
    """

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be a 3-channel BGR image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32))
    processed = cv2.equalizeHist(resized)
    normalized = processed.astype("float32") / 255.0

    processed_image = np.expand_dims(normalized, axis=(0, -1))

    return processed_image