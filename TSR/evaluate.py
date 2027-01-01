
import os
import cv2
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. Chemins
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "tsr_model.keras")

TEST_CSV = os.path.join(DATASET_DIR, "Test.csv")
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")

IMAGE_SIZE = (32, 32)

# ==========================================
# 2. Charger les données de test
# ==========================================

print("Chargement des données de test...")

df = pd.read_csv(TEST_CSV)
labels_df = pd.read_csv(LABELS_CSV)

X_test = []
y_test = []

for index, row in df.iterrows():

    image_path = os.path.join(DATASET_DIR, row["Path"])

    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    # Même prétraitement que pendant l'entraînement
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, IMAGE_SIZE)
    processed = cv2.equalizeHist(resized)

    # Normalisation
    processed = processed.astype("float32") / 255.0

    X_test.append(processed.reshape(32, 32, 1))
    y_test.append(int(row["ClassId"]))

    if (index + 1) % 2000 == 0:
        print(f"{index + 1}/{len(df)} images chargées")

X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test, dtype=np.int32)

print("\nDataset de test :", X_test.shape)
print("Nombre de classes :", len(np.unique(y_test)))

# ==========================================
# 3. Charger le modèle
# ==========================================

print("\nChargement du modèle...")

model = load_model(MODEL_PATH)

print("Modèle chargé avec succès !")

# ==========================================
# 4. Effectuer les prédictions
# ==========================================

print("\nPrédiction sur les images de test...")

predictions = model.predict(X_test, batch_size=64, verbose=1)

y_pred = np.argmax(predictions, axis=1)

# ==========================================
# 5. Calculer les performances
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== RÉSULTATS DE TEST ==========")
print(f"Accuracy : {accuracy * 100:.2f}%")

target_names = (
    labels_df.sort_values("ClassId")["Name"].tolist()
)

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(43)),
    target_names=target_names,
    zero_division=0
)

print("\nRapport de classification :")
print(report)

# ==========================================
# 6. Sauvegarder les résultats
# ==========================================

results_dir = os.path.join(BASE_DIR, "results")
os.makedirs(results_dir, exist_ok=True)

# Rapport texte
with open(
    os.path.join(results_dir, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Test Accuracy : {accuracy * 100:.2f}%\n\n")
    file.write(report)

# Matrice de confusion CSV
cm = confusion_matrix(y_test, y_pred, labels=list(range(43)))

cm_df = pd.DataFrame(
    cm,
    index=target_names,
    columns=target_names
)

cm_df.to_csv(
    os.path.join(results_dir, "confusion_matrix.csv"),
    encoding="utf-8-sig"
)

print("\nRésultats sauvegardés dans le dossier results/")
