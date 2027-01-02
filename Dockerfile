
FROM python:3.11-slim

# Définir le répertoire de travail
WORKDIR /app

# Installer les dépendances système nécessaires
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copier et installer les dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt

# Copier le code de l'API
COPY app/ ./app/

# Copier la configuration et les migrations Alembic
COPY alembic.ini .
COPY migrations/ ./migrations/

# Copier le modèle et les labels
COPY models/tsr_model.h5 ./models/tsr_model.h5
COPY dataset/labels.csv ./dataset/labels.csv

# Exposer le port de l'API
EXPOSE 8000

# Lancer FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
