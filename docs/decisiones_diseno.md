# Decisiones de Diseño — Parcial P3

Sistema AutoML para predicción de venta financiera (clasificación binaria).
Pipeline orquestado con Airflow, trazabilidad con MLflow, contenerizado con Docker.

---

## D1 — Tipo de decay

**Decisión:** decay relativo = `(AUC_train - AUC_test) / AUC_train × 100`

**Justificación:**
El decay relativo normaliza la caída de rendimiento respecto al nivel de
partida del modelo. Un modelo con AUC_train=0.95 que cae a 0.85 tiene un
decay del 10.5%; uno con AUC_train=0.70 que cae a 0.60 tiene un decay del
14.3%. El decay absoluto (0.10 en ambos casos) no distingue estos escenarios.
En un contexto de campaña financiera con ~3% de positivos, los modelos tienden
a AUC altos; el decay relativo es más exigente y penaliza más el sobreajuste
en modelos que parten de una base alta.

**Umbral:** `max_decay_percent = 10.0` (configurable en `config/config.yaml`).

---

## D2 — Cómputo secuencial o paralelo

**Decisión:** paralelo con `joblib.Parallel(backend="loky")`, configurable
via `parallel: true/false` en `config.yaml` o flag `--parallel` en CLI.

**Justificación:**
Con 9 modelos y tiempos de fit que van de 0.07s (KNN) a 8.06s (MLP/CatBoost),
el entrenamiento secuencial suma ~35s. Con `loky` (multiprocessing, no threads)
se evita el GIL de Python y se obtiene un speed-up real. El speed-up medido
en la corrida de referencia fue **4.12×** (35.31s → 8.57s, 24 núcleos).

El límite teórico de Amdahl con el modelo más lento (8.57s) es
`35.31 / 8.57 ≈ 4.12×`, lo que indica que el overhead de serialización IPC
es mínimo. Se usa `n_jobs=1` dentro de cada estimador durante el fit paralelo
para evitar sobre-suscripción (24 workers × 24 hilos internos).

XGBoost y CatBoost usan GPU (`device=cuda` / `task_type=GPU`) cuando
`use_gpu: auto` detecta `nvidia-smi`. LightGBM permanece en CPU porque
los wheels de pip no incluyen soporte CUDA en Windows.

---

## D3 — Granularidad del DAG

**Decisión:** 8 tareas en cadena lineal:
`validar_datos → preprocesar → optimizar_hiperparametros → entrenar_modelos → backtesting → seleccionar_campeon → registrar_experimentos → generar_reporte`

**Justificación:**
Se eligió granularidad media deliberadamente:

- **Una tarea monolítica** (`main.py` completo) impediría reintentar etapas
  individuales. Si el entrenamiento falla, habría que reprocesar los datos.
- **Una tarea por modelo** (9 tareas paralelas en Airflow) añade overhead de
  scheduling y complica el XCom. El paralelismo ya está resuelto dentro de
  `entrenar_modelos` con `joblib`.
- **8 tareas** permite reintentar desde el punto de fallo, mantiene el DAG
  legible y mapea 1-a-1 con las etapas conceptuales del pipeline: validacion,
  preprocesamiento, HPO, entrenamiento, backtesting, seleccion, registro y reporte.

`validar_datos` actúa como compuerta: si los datos no pasan la validación,
el DAG se detiene antes de gastar cómputo en preprocesamiento y entrenamiento.

Las tareas se comunican via XCom con **rutas de archivos**, nunca con objetos
grandes (modelos o DataFrames), para no saturar la base de datos de Airflow.

---

## D4 — Métrica de negocio

**Decisión:** Ganancia Esperada por Campaña (GEC):

```
GEC = recall × valor_cliente − (1 − precision) × costo_contacto
```

**Parámetros** (configurables en `config.yaml`, bloque `metrica_negocio`):
- `valor_cliente = 500` (ingreso esperado por cliente convertido, en unidades monetarias)
- `costo_contacto = 50` (costo operativo de contactar a un cliente que no compra)

**Justificación:**
El AUC mide discriminación global pero no captura el costo asimétrico del
negocio. En una campaña de venta financiera con ~3% de positivos:

- **Falso negativo** (no contactar a quien sí compraría): costo = `valor_cliente`
- **Falso positivo** (contactar a quien no compra): costo = `costo_contacto`

La GEC traduce precision y recall a unidades monetarias, alineando el criterio
de selección del modelo con el objetivo real del negocio. Se calcula con el
umbral óptimo de F1 (no 0.5), que es crítico con clases desbalanceadas.

**Rol en `GetBestModel()`:** tercer nivel de desempate, después de
`avg_decay_pct` y `avg_auc_backtest`. Gana el modelo con mayor GEC.

---

## D5 — Estrategia de HPO

**Decisión:** Optuna con sampler TPE (Tree-structured Parzen Estimator),
reemplazando `RandomizedSearchCV` de la P2.

**Justificación:**

| Criterio | RandomizedSearchCV (P2) | Optuna TPE (P3) |
|---|---|---|
| Exploración | Aleatoria uniforme | Guiada por modelo probabilístico |
| Convergencia | Lenta (no aprende) | Más rápida (aprende de trials anteriores) |
| Integración MLflow | Manual | `MLflowCallback` nativo |
| Pruning | No | Sí (MedianPruner, opcional) |
| Librería del mercado | No (scikit-learn interno) | Sí (Optuna) |

TPE construye dos distribuciones: una para configuraciones con buen score y
otra para las malas. En cada trial, sugiere parámetros que maximizan la
razón entre ambas distribuciones. Con 20 trials, TPE típicamente supera a
búsqueda aleatoria porque concentra los trials en zonas prometedoras.

El contrato de salida de `optimizar_modelo()` es idéntico al de la P2,
por lo que `training.py` no requirió cambios.

---

## D6 — Gestor de experimentos

**Decisión:** MLflow con backend SQLite y artifacts en sistema de archivos local.

**Justificación:**
MLflow fue elegido sobre Neptune y otras alternativas por:

1. **Open source y self-hosted:** no requiere cuenta externa ni envío de datos
   a terceros. Crítico para datos financieros.
2. **Model Registry integrado:** permite promover el campeón a `Production`
   sin herramientas adicionales.
3. **Integración nativa con Optuna:** `MLflowCallback` registra cada trial
   automáticamente.
4. **UI web:** comparación visual de experimentos en `http://localhost:5000`.

**Trazabilidad registrada por run (tags obligatorios §5.2):**
- `git_commit`: hash corto del commit activo (`git rev-parse --short HEAD`)
- `git_branch`: rama activa (`git rev-parse --abbrev-ref HEAD`)
- `data_hash`: MD5 de todos los CSV de entrada (orden alfabético)
- `docker_image`: nombre de la imagen via variable de entorno `DOCKER_IMAGE`
- `config_hash`: MD5 del `config.yaml` serializado (orden de claves fijo)
- `airflow_dag_run_id`: ID del run de Airflow via variable de entorno `AIRFLOW_RUN_ID`
- Config completa como parámetros
- Métricas: AUC train/test, decay, tiempo, CPU%, RAM, tamaño del .pkl
- Artefactos: metadata JSON, modelo .pkl

**Backend SQLite** fue elegido sobre PostgreSQL para simplificar el
`docker-compose.yml` (un servicio menos). En producción se reemplazaría
por PostgreSQL con una línea en `docker-compose.yml`.

---

## D7 — Idempotencia

**Decisión:** el `dag_run_id` de Airflow se usa como identificador único
de cada corrida en todos los componentes del pipeline.

**Implementación:**
- El directorio de salida en `data/output/` usa `dag_run_id` como nombre
  (en lugar del timestamp generado en `crear_directorio_corrida()`).
- MLflow usa `run_name=dag_run_id` para que re-ejecuciones actualicen
  el mismo experimento en lugar de crear duplicados.
- `promover_campeon()` usa `archive_existing_versions=True`, por lo que
  re-ejecuciones solo actualizan la versión `Production`.
- El preprocesamiento usa semilla fija (`random_seed=42`), por lo que
  los mismos datos producen el mismo split.

**Resultado:** ejecutar el DAG dos veces con los mismos datos produce
exactamente los mismos artefactos en el mismo directorio, sin acumulación
de basura en `data/output/` ni en MLflow.

---

## D8 — Lógica de GetBestModel()

**Decisión:** selección en tres niveles de criterio, en orden de prioridad:

1. **Filtro de elegibilidad:** `decay <= max_decay_percent` Y `auc_test >= min_auc_test`.
   Modelos que no pasan este filtro no son candidatos.

2. **Criterio principal (con backtesting):** menor `avg_decay_pct` en las olas
   de backtesting walk-forward. Mide estabilidad temporal: un modelo estable
   mes a mes es más valioso en producción que uno con AUC puntual alto pero
   variable.

3. **Desempate nivel 1:** mayor `avg_auc_backtest` (mejor rendimiento promedio
   en las olas).

4. **Desempate nivel 2 (P3):** mayor Ganancia Esperada por Campaña (GEC).
   Traduce el rendimiento a unidades de negocio.

5. **Sin backtesting:** mayor `auc_test` (comportamiento P1, como fallback).

6. **Drift severo:** candidatos con alerta en todas las olas se descartan,
   registrando `razon_cambio_campeon` en los metadatos.

**Justificación:**
En producción, el modelo se reentrenará mensualmente con nuevas particiones.
La estabilidad temporal (avg_decay_pct bajo) predice mejor el comportamiento
futuro que el AUC en un corte fijo. En la corrida oficial del pipeline P3 orquestado
con Airflow (`manual__2026-10-19T02-25-47`), `GetBestModel()` evaluó a todos los
candidatos sobre las 4 olas mensuales de backtesting walk-forward.
`naive_bayes_gaussiano` resultó seleccionado como campeón indiscutible debido a su
mínima degradación temporal: un `avg_decay_pct` de apenas **0.98%** (frente a 1.03%
de SVM Lineal, 2.98% de CatBoost y 6.40% de XGBoost con alerta de drift) y un decay
en test de solo **0.17%**, siendo promovido automáticamente a la etapa `Production`
en el MLflow Model Registry. Adicionalmente, su tiempo de ajuste ultra-rápido (0.43 s)
minimiza el costo computacional del reentrenamiento periódico.

---

## D9 — Periodicidad de ejecución en producción

**Decisión actual:** `schedule=None` (ejecución manual).

**Justificación para el parcial:** el dataset tiene particiones mensuales
fijas (marzo-diciembre 2022). No hay llegada continua de datos, por lo que
una ejecución programada no tiene sentido en el contexto de la entrega.

**Recomendación para producción:**

```
schedule="0 1 1 * *"   # primer día de cada mes a la 1:00 AM
```

**Razonamiento:**
- Los datos son particiones mensuales (`p_fecinformacion` con granularidad
  mensual). El reentrenamiento tiene sentido al recibir cada nueva partición.
- La hora 1:00 AM evita contención con procesos batch nocturnos.
- El backtesting walk-forward ya está diseñado para ventana expandida mensual,
  por lo que el pipeline es naturalmente compatible con esta periodicidad.

**Alternativa:** trigger por evento (sensor de Airflow que detecta la llegada
de un nuevo archivo CSV en `data/input/`), que es más robusto que el cron
cuando la llegada de datos no es exactamente el día 1.

**Reintentos:** configurables desde `config.yaml` (bloque `airflow`):
```yaml
airflow:
  retries: 2
  retry_delay_minutes: 3
```
El DAG lee estos valores en `default_args`; no hay valores fijos en el código.

---

## Resumen de archivos modificados por decisión

| Decisión | Archivos afectados |
|---|---|
| D1 — Decay relativo | `src/evaluation.py`, `config/config.yaml` |
| D2 — Paralelismo | `src/parallelism.py`, `src/training.py`, `src/monitoring.py`, `config/config.yaml` |
| D3 — Granularidad DAG | `dags/automl_dag.py` |
| D4 — Métrica negocio | `src/evaluation.py`, `config/config.yaml` |
| D5 — Optuna TPE | `src/hpo.py`, `requirements.txt` |
| D6 — MLflow | `src/registry.py`, `config/config.yaml`, `requirements.txt` |
| D7 — Idempotencia | `dags/automl_dag.py`, `src/registry.py` |
| D8 — GetBestModel | `src/evaluation.py` |
| D9 — Periodicidad | `dags/automl_dag.py`, `config/config.yaml` |
| Logs de cómputo | `src/monitoring.py`, `src/training.py` |
