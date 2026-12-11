#!/usr/bin/env bash
# CI local (extra de la Seccion 4.4, nivel "CI local"). Lo ejecuta Jenkins (Jenkinsfile) en cada
# commit a la rama vigilada. Adaptado de scripts/ci_local.sh del repo del profesor (S14):
#   imagen, pruebas (pytest), DAG que cargan y datos reales descargados de Drive.
set -euo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
IMG="automl-mcd402:latest"
RAIZ="$(pwd -W 2>/dev/null || pwd)"
corre() { docker run --rm -v "$RAIZ:/app" -w /app "$IMG" "$@"; }

echo "== 1/4 Construir la imagen del proyecto"
docker build -q -t "$IMG" . > /dev/null
echo "== 2/4 Pruebas (pytest, las mismas del CI de GitHub)"
docker run --rm -v "$RAIZ:/w" -v pip-cache-ci:/root/.cache/pip -w /w python:3.11-slim \
  bash -c "pip install -q -r requirements-ci.txt && pytest -q -p no:cacheprovider tests"
echo "== 3/4 Los DAG cargan sin errores"
corre python tests/validar_dags.py
echo "== 4/4 Datos reales: descarga de Drive y validacion"
corre python scripts/validar_datos.py
echo "CI en verde"
