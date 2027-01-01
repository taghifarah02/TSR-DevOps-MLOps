
import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# ==========================================
# 1. Chemins
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "tsr_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "dataset", "labels.csv")

IMAGE_SIZE = (32, 32)

# ==========================================
# 2. Charger le modèle et les classes
# ==========================================

print("Chargement du modèle...")

model = load_model(MODEL_PATH)

labels_df = pd.read_csv(LABELS_PATH)
labels_df = labels_df.sort_values("ClassId")

class_names = labels_df["Name"].tolist()

print("Modèle chargé !")
print("Nombre de classes :", len(class_names))

# Initialiser le modèle avant la webcam
dummy_input = np.zeros((1, 32, 32, 1), dtype=np.float32)
model(dummy_input, training=False)

print("Modèle prêt pour les prédictions !")

# ==========================================
# 3. Ouvrir la webcam
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam.")
    exit()

print("\nWebcam démarrée !")
print("Appuie sur Q pour quitter.")

# ==========================================
# 4. Prédiction en temps réel
# ==========================================

frame_count = 0
last_text = "Detection en cours..."
last_class_id = -1

while True:

    ret, frame = cap.read()

    if not ret:
        print("Erreur : impossible de lire la webcam.")
        break

    frame_count += 1

    # Effectuer une prédiction toutes les 5 frames
    if frame_count % 5 == 0:

        # Prétraitement identique à l'entraînement
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, IMAGE_SIZE)
        processed = cv2.equalizeHist(resized)

        processed = processed.astype("float32") / 255.0
        processed = processed.reshape(1, 32, 32, 1)

        # Prédiction directe avec Keras
        predictions = model(processed, training=False).numpy()

        last_class_id = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][last_class_id]) * 100

        class_name = class_names[last_class_id]

        last_text = f"{class_name} : {confidence:.2f}%"

    # Affichage du résultat
    cv2.putText(
        frame,
        last_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Class ID : {last_class_id}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("TSR - Traffic Sign Recognition", frame)

    # Quitter avec Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# 5. Fermer la webcam
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("Test webcam termine.")
