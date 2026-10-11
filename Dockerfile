FROM python:3.11-slim

# Dependencias del sistema necesarias para catboost y lightgbm
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements.txt

# El codigo se monta como volumen en docker-compose;
# COPY solo aplica cuando se construye la imagen standalone.
COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8080 5000
