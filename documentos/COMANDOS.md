# Comandos de Ejecucion

## 1. Instalar dependencias (solo la primera vez)
```bash
pip install -r requirements.txt
```

## 2. Correr el pipeline

Con las 10 particiones del dataset — modo paralelo (entrega P2):
```bash
python -u main.py --input data/input --config config/config.yaml --parallel
```

Sin paralelismo — modo secuencial (comportamiento P1):
```bash
python -u main.py --input data/input --config config/config.yaml
```

Con un solo archivo CSV:
```bash
python -u main.py --input data/input/train.csv --config config/config.yaml --parallel
```

## 3. Generar visualizaciones de P1 (CatBoost)
```bash
python src/visualizaciones_p1.py
```

---

Los artefactos de cada corrida quedan en `data/output/YYYY-MM-DD_HH-MM-SS/`.
