
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from app.preprocessing import preprocess_image


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(BASE_DIR, "dataset", "Test.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "tsr_model.h5")
OUTPUT_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")

NUM_CLASSES = 43
CLASS_LABELS = list(range(NUM_CLASSES))


# ============================================================
# 2. CHARGEMENT DU DATASET ET DU MODÈLE
# ============================================================

print("Chargement du dataset...")

df = pd.read_csv(CSV_PATH)

print(f"Nombre d'images : {len(df)}")

print("\nChargement du modèle CNN...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Modèle chargé avec succès.")


# ============================================================
# 3. PRÉDICTION SUR LE DATASET DE TEST
# ============================================================

y_true = []
y_pred = []

print("\n===== ÉVALUATION DU MODÈLE =====")

for index, row in enumerate(df.itertuples(index=False), start=1):

    image_path = os.path.join(BASE_DIR, "dataset", row.Path)

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")

    # Prétraitement identique à celui de l'API
    processed = preprocess_image(image)

    # Prédiction
    probabilities = model(processed, training=False).numpy()[0]

    predicted_class = int(np.argmax(probabilities))
    actual_class = int(row.ClassId)

    y_true.append(actual_class)
    y_pred.append(predicted_class)

    # Affichage de la progression
    if index % 1000 == 0 or index == len(df):
        print(f"{index}/{len(df)} images traitées")


# ============================================================
# 4. CALCUL DES MÉTRIQUES
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision_macro = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)

recall_macro = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)

f1_macro = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

precision_weighted = precision_score(
    y_true, y_pred, average="weighted", zero_division=0
)

recall_weighted = recall_score(
    y_true, y_pred, average="weighted", zero_division=0
)

f1_weighted = f1_score(
    y_true, y_pred, average="weighted", zero_division=0
)


# ============================================================
# 5. AFFICHAGE DES RÉSULTATS
# ============================================================

print("\n" + "=" * 55)
print("              RÉSULTATS GLOBAUX")
print("=" * 55)

print(f"Accuracy           : {accuracy:.4f}")
print(f"Precision Macro    : {precision_macro:.4f}")
print(f"Recall Macro       : {recall_macro:.4f}")
print(f"F1-score Macro     : {f1_macro:.4f}")

print("-" * 55)

print(f"Precision Weighted : {precision_weighted:.4f}")
print(f"Recall Weighted    : {recall_weighted:.4f}")
print(f"F1-score Weighted  : {f1_weighted:.4f}")


print("\n" + "=" * 55)
print("              RAPPORT PAR CLASSE")
print("=" * 55)

print(
    classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        zero_division=0
    )
)


# ============================================================
# 6. MATRICE DE CONFUSION
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=CLASS_LABELS
)

correct_predictions = int(np.trace(cm))
total_predictions = int(cm.sum())
incorrect_predictions = total_predictions - correct_predictions

print("\n===== RÉSUMÉ DE LA MATRICE DE CONFUSION =====")
print(f"Prédictions correctes   : {correct_predictions}")
print(f"Prédictions incorrectes : {incorrect_predictions}")
print(f"Total                   : {total_predictions}")


# ============================================================
# 7. GÉNÉRATION ET SAUVEGARDE DU GRAPHIQUE
# ============================================================

print("\nGénération de la matrice de confusion...")

fig, ax = plt.subplots(figsize=(18, 16))

heatmap = ax.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

# Titre
ax.set_title(
    "Matrice de confusion - CNN Traffic Sign Recognition",
    fontsize=16,
    fontweight="bold",
    pad=20
)

# Barre de couleur
colorbar = fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
colorbar.set_label("Nombre d'images", fontsize=11)

# Axes
ax.set_xlabel("Classe prédite", fontsize=12, labelpad=12)
ax.set_ylabel("Classe réelle", fontsize=12, labelpad=12)

ax.set_xticks(CLASS_LABELS)
ax.set_yticks(CLASS_LABELS)

ax.tick_params(axis="both", labelsize=8)

# Affichage de la grille
ax.set_xticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
ax.set_yticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)

ax.grid(
    which="minor",
    color="white",
    linestyle="-",
    linewidth=0.3
)

ax.tick_params(which="minor", bottom=False, left=False)

# Informations complémentaires
fig.text(
    0.5,
    0.015,
    f"Images de test : {total_predictions} | "
    f"Classes : {NUM_CLASSES} | "
    f"Accuracy : {accuracy * 100:.2f}%",
    ha="center",
    fontsize=11
)

# Ajustement et sauvegarde
plt.tight_layout(rect=[0, 0.04, 1, 1])

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print(f"\nMatrice de confusion sauvegardée : {OUTPUT_PATH}")

print("\n===== ÉVALUATION TERMINÉE AVEC SUCCÈS =====")
