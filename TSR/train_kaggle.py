
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# -----------------------------
# 1. Configuration
# -----------------------------

DATASET_DIR = "dataset"
MODEL_DIR = "models"

IMG_SIZE = 32
BATCH_SIZE = 64
EPOCHS = 20
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------------
# 2. Chargement du dataset
# -----------------------------

df = pd.read_csv(os.path.join(DATASET_DIR, "Train.csv"))

X = []
y = []

print("Chargement des images...")

for index, row in df.iterrows():
    image_path = os.path.join(DATASET_DIR, row["Path"])

    image = cv2.imread(image_path)

    if image is None:
        print("Image ignorée :", image_path)
        continue

    # Même preprocessing que celui testé
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    processed = cv2.equalizeHist(resized)

    X.append(processed)
    y.append(int(row["ClassId"]))

    if (index + 1) % 5000 == 0:
        print(f"{index + 1}/{len(df)} images chargées")

X = np.array(X, dtype=np.float32) / 255.0
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
y = np.array(y, dtype=np.int32)

print("Dataset chargé :", X.shape)
print("Nombre de classes :", len(np.unique(y)))

# -----------------------------
# 3. Séparation Train / Validation
# -----------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)

print("Train :", X_train.shape)
print("Validation :", X_val.shape)

# -----------------------------
# 4. Construction du CNN
# -----------------------------

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

    layers.Conv2D(60, (5, 5), activation="relu"),
    layers.Conv2D(60, (5, 5), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),

    layers.Conv2D(30, (3, 3), activation="relu"),
    layers.Conv2D(30, (3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),

    layers.Dropout(0.5),
    layers.Flatten(),

    layers.Dense(500, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(43, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# 5. Callbacks
# -----------------------------

checkpoint = ModelCheckpoint(
    os.path.join(MODEL_DIR, "tsr_model.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# -----------------------------
# 6. Entraînement
# -----------------------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint, early_stopping],
    verbose=1
)

# -----------------------------
# 7. Évaluation sur validation
# -----------------------------

loss, accuracy = model.evaluate(X_val, y_val, verbose=0)

print("\nRésultats de validation :")
print(f"Loss     : {loss:.4f}")
print(f"Accuracy : {accuracy * 100:.2f}%")

print("\nModèle sauvegardé dans models/tsr_model.keras")
