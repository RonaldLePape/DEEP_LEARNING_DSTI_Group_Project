# Image Python légère (CPU)
FROM python:3.11-slim

# Dépendances système légères utiles à Pillow/ffmpeg (affichage/vidéo optionnels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Répertoire de travail
WORKDIR /app

# Dépendances Python (torch CPU + gradio + transformers + pillow + numpy)
# Torch CPU depuis l’index officiel CPU
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "torch==2.*" "torchvision==0.*" "torchaudio==2.*" \
      --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir gradio transformers pillow numpy safetensors

# Copier le code et le dossier modèle
COPY web_app_gradio.py /app/
COPY model /app/model

# (Optionnel) Forcer un mode complètement hors-ligne pour Transformers
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_DISABLE_TELEMETRY=1

# Port Gradio
EXPOSE 7860

# Lancement : attention au nom du fichier (tout en minuscules ici)
# Le script attend --local-model-dir, on le pointe vers /app/model et on bind 0.0.0.0
CMD ["python", "web_app_gradio.py", "--local-model-dir", "/app/model", "--host", "0.0.0.0", "--port", "7860"]
