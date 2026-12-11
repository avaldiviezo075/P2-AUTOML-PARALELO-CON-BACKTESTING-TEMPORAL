#!/usr/bin/env bash
# CD y CT locales (extra de la Seccion 4.4, niveles "CI + CD" y "CI + CD + CT"). Jenkins lo ejecuta
# solo si el CI paso. Adaptado de scripts/cd_local.sh del repo del profesor (S14):
#   1) despliega la imagen y los DAG en Airflow   2) CT inicial: entrena el champion si no hay
#   3) gate del champion   4) inferencia del mes siguiente -> monitoreo -> gatillo D20 -> challenger D21
#   5) resultado: si un challenger gano, queda esperando la aprobacion humana (DAG aprobacion_challenger)
# Variables (parametros del Jenkinsfile):
#   ENTRENAR       = auto (solo si no hay champion) | si | no
#   MES            = mes a procesar (vacio = el siguiente al ultimo procesado en este Airflow)
#   FORZAR_GATILLO = no | si (gatillo forzado y declarado, enunciado 4.1)
set -euo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
ENTRENAR="${ENTRENAR:-auto}"; MES="${MES:-}"; FORZAR_GATILLO="${FORZAR_GATILLO:-no}"
RUN="jenkins${BUILD_NUMBER:-local}_$(date +%H%M%S)"

af()  { docker compose exec -T airflow-scheduler airflow "$@" < /dev/null 2>/dev/null | grep -v "^\[" || true; }
py()  { docker compose exec -T -w /app airflow-scheduler python "$@" < /dev/null 2>/dev/null; }
sql() { docker compose exec -T postgres psql -U airflow -d airflow -tAc "$1" < /dev/null | tr -d '\r '; }
esperar() {   # dag run_id
  for i in $(seq 1 360); do
    st=$(sql "select state from dag_run where dag_id='$1' and run_id='$2'")
    case "$st" in success) echo "   $1 $2: success"; return 0;; failed) echo "   $1 $2: failed"; return 1;; esac
    sleep 10
  done; echo "   $1 $2: timeout"; return 1
}
esperar_todo() {   # espera a que no quede ningun DAG corriendo (monitoreo y challenger se disparan solos)
  sleep 20
  for i in $(seq 1 360); do
    [ "$(sql "select count(*) from dag_run where state in ('running','queued')")" = "0" ] && return 0
    sleep 10
  done; echo "   timeout esperando los DAG"; return 1
}

echo "== 1/5 Desplegar la imagen y los DAG en Airflow"
mkdir -p mlflow
docker compose up -d --build
for i in $(seq 1 60); do af dags list | grep -q inferencia_venta_financiera && break; sleep 5; done
for d in automl_venta_financiera inferencia_venta_financiera monitoreo_venta_financiera aprobacion_challenger; do
  af dags unpause "$d" > /dev/null
done
af dags list-import-errors

echo "== 2/5 CT inicial: ENTRENAR=$ENTRENAR"
if [ "$ENTRENAR" = "si" ] || { [ "$ENTRENAR" = "auto" ] && ! py scripts/gate_champion.py --existe > /dev/null; }; then
  af dags trigger automl_venta_financiera -r "ct_$RUN" > /dev/null && esperar automl_venta_financiera "ct_$RUN"
else
  echo "   se mantiene el champion vigente"
fi

echo "== 3/5 Gate del champion"
py scripts/gate_champion.py

[ -n "$MES" ] || MES=$(py scripts/siguiente_mes.py | tail -1)
echo "== 4/5 Inferencia de $MES -> monitoreo -> gatillo (D20)"
af dags trigger inferencia_venta_financiera -r "inf_${MES}_$RUN" -c "{\"mes\": \"$MES\"}" > /dev/null
esperar inferencia_venta_financiera "inf_${MES}_$RUN"
esperar_todo
if [ "$FORZAR_GATILLO" = "si" ]; then
  MEDIDO="p$(( ${MES#p} - 1 ))"
  echo "   gatillo forzado y declarado (enunciado 4.1): challenger comparado en $MEDIDO"
  af dags trigger automl_venta_financiera -r "ct_forzado_$RUN" -c "{\"modo\": \"challenger\", \"mes_comparacion\": \"$MEDIDO\", \"origen_gatillo\": \"$MES\", \"demostracion\": \"Gatillo forzado desde Jenkins (enunciado 4.1)\"}" > /dev/null
  esperar automl_venta_financiera "ct_forzado_$RUN"
fi

echo "== 5/5 Resultado"
sql "select dag_id||' | '||run_id||' | '||state from dag_run where start_date > now() - interval '3 hours' order by start_date" | tail -8
py -c "
import json, os
from mlflow.tracking import MlflowClient
from src.inference import cargar_config
c = cargar_config(); m = c['mlflow']; cl = MlflowClient(m['tracking_uri'])
g = json.load(open(os.path.join('data', 'monitoring', '$MES', 'gatillo_$MES.json'), encoding='utf-8'))
print('Gatillo de $MES:', 'disparado (' + str(g.get('regla')) + ')' if g.get('disparado') else 'no disparado')
al = cl.get_registered_model(m['modelo_registrado']).aliases
print('Aliases:', al)
print('Challenger esperando la aprobacion humana (DAG aprobacion_challenger)' if m['alias_challenger'] in al
      else 'No hay challenger pendiente: el champion sigue')
"
echo "CD/CT terminado. Airflow: http://localhost:8080 · MLflow: http://localhost:5000 · tablero: reports/index.html"
