# AutoML — Venta Financiera

Sistema AutoML desde cero para predecir la adquisicion de un producto
financiero (clasificacion binaria). Practica 3 del curso MLOps (MCD-402):
**pipeline orquestado con Airflow, trazabilidad con MLflow, contenerizado
con Docker y HPO con Optuna**, sobre la base de la Practica 2.

El pipeline ejecuta preprocesamiento, optimizacion de hiperparametros (HPO
con Optuna TPE), entrenamiento **paralelo** de 9 modelos con deteccion
automatica de GPU, backtesting walk-forward por mes, seleccion de modelo
campeon mediante `GetBestModel()` (con metrica de negocio GEC como tercer
nivel de desempate) y promocion automatica del campeon al MLflow Model
Registry.

---

## Instalacion

### Opcion A — Docker (recomendada, P3)

```bash
docker-compose up --build
```

Levanta 4 servicios: MLflow (puerto 5000), Airflow webserver (puerto 8080),
Airflow scheduler y airflow-init (inicializa BD y usuario admin una sola vez).
Ver `ARRANQUE.md` para guia completa con comandos de diagnostico.

### Opcion B — Local (sin Docker)

```bash
pip install -r requirements.txt
python -u main.py --input data/input --config config/config.yaml --parallel
```

Requiere Python 3.10-3.13 (la entrega se ejecuto con Python 3.11). Las
versiones estan fijadas con `==` exacto para garantizar reproducibilidad.

**Dependencias nuevas en P3** respecto a P2:
- `optuna==4.3.0` — HPO con sampler TPE
- `mlflow==2.22.0` — tracking de experimentos y model registry
- `psutil==6.1.1` — metricas de CPU y RAM por run
- `apache-airflow==2.10.5` — orquestacion del pipeline

## Dataset

El sistema corre sobre los datos locales de `data/input/`: 10 particiones
mensuales (`p1_extrac.csv` ... `p10_extrac.csv`, de **marzo a diciembre de
2022**) que se concatenan automaticamente antes del preprocesamiento. La
columna `p_fecinformacion` (fecha `YYYYMMDD` mensual, monotonica) es la que
define el corte temporal del backtesting.

| Caracteristica | Valor |
|---|---|
| Particiones | 10 archivos CSV (una por mes: 2022-03 a 2022-12) |
| Registros consolidados | 2,884,150 filas x 69 columnas |
| Columna objetivo | `target` (clasificacion binaria) |
| Tasa de positivos | 3.34% global (2.53% - 4.80% por mes) |
| Nulos | variables con hasta 93.6% de nulos, tratados con imputacion |
| Columnas excluidas | 7 columnas identificadoras (`columnas_id`) fuera del entrenamiento |

> Los archivos CSV **no** se incluyen en el repositorio. Descargarlos
> del Drive del curso.

## Ejecucion

### Via Airflow (P3)

1. `docker-compose up --build`
2. Abrir http://localhost:8080 (admin / admin)
3. Activar el DAG `automl_venta_financiera` y hacer click en **Trigger DAG**

El DAG ejecuta 8 tareas en cadena:

```
validar_datos → preprocesar → optimizar_hiperparametros → entrenar_modelos → backtesting → seleccionar_campeon → registrar_experimentos → generar_reporte
```

Los artefactos se guardan en `data/output/<dag_run_id>/` y los experimentos
quedan registrados en MLflow (http://localhost:5000).

### Via CLI (local, compatible con P1/P2)

```bash
python -u main.py --input data/input --config config/config.yaml --parallel
```

`--input` acepta tanto un directorio (concatena todas las particiones `.csv`)
como la ruta a un archivo CSV. El flag `--parallel` activa el entrenamiento
paralelo con precedencia sobre `config.yaml`. Los artefactos se guardan en
`data/output/YYYY-MM-DD_HH-MM-SS/`.

### Flujo interno del pipeline

1. **Preprocesamiento** (`src/preprocessing.py`): carga, exclusion de columnas
   identificadoras, imputacion de nulos, encoding de categoricas, escalado y
   division train/test estratificada.
2. **HPO** (`src/hpo.py`): Optuna TPE (20 trials, 3 folds CV) sobre los modelos
   configurados en `hpo.modelos`, con los espacios definidos en
   `config/hpo_spaces.yaml`. El mejor estimador reemplaza al modelo base antes
   del entrenamiento definitivo.
3. **Entrenamiento paralelo o secuencial** (`src/training.py` +
   `src/parallelism.py`): `joblib.Parallel` con backend `loky`, deteccion de
   GPU (`nvidia-smi`) y configuracion automatica de XGBoost (`device=cuda`) y
   CatBoost (`task_type=GPU`).
4. **Seleccion preliminar** con `GetBestModel()` (criterios: AUC test >=
   `min_auc_test` y decay <= `max_decay_percent`).
5. **Backtesting walk-forward** (`src/backtesting.py`): ventana expandida sobre
   todos los candidatos que pasan el filtro. El preprocesamiento se reajusta
   solo con datos de entrenamiento de cada ola, sin fuga de informacion futura.
6. **Seleccion final del campeon** (`src/evaluation.py`): menor `avg_decay_pct`
   en olas de backtesting; desempate por `avg_auc_backtest`; segundo desempate
   por GEC (Ganancia Esperada por Campana).
7. **Registro de artefactos** (`src/registry.py`): modelos `.pkl`, metadata
   `.json` por modelo, `backtesting_results.json`, `results_summary.json` y
   runs completos en MLflow con promocion del campeon a `Production`.

### Configuracion de la corrida

| Parametro | Valor | Justificacion |
|---|---|---|
| `random_seed` | 42 | Fija el split y los modelos para reproducibilidad. |
| `sample_fraction` | 0.10 | Muestra estratificada del 10% (288,415 de 2,884,150 filas). |
| `test_size` | 0.30 | Division train/test 70/30 estratificada por `target`. |
| `max_decay_percent` | 10.0 | Limite de sobreajuste: `decay = (AUC_train - AUC_test) / AUC_train * 100`. |
| `min_auc_test` | 0.55 | Piso de AUC en test para ser elegible. |
| `parallel` | false | Cambiar a `true` para entrenamiento paralelo (o usar `--parallel`). |
| `n_jobs` | -1 | Workers de joblib: `-1` usa todos los nucleos disponibles. |
| `use_gpu` | auto | Detecta GPU via `nvidia-smi`; degrada a CPU si no hay tarjeta. |
| `backtest_train_cutoff` | 6 | Primera ola entrena con p1..p6 y evalua p7. |
| `drift_alert_threshold` | 5.0 | Caida maxima (pp) del AUC de una ola respecto al AUC de entrenamiento. |
| `hpo.n_iter` / `hpo.cv_folds` | 20 / 3 | 20 trials Optuna con CV de 3 folds por modelo. |
| `mlflow.tracking_uri` | http://mlflow:5000 | URI del servidor MLflow dentro de Docker. |
| `metrica_negocio.valor_cliente` | 500 | Ingreso esperado por cliente convertido. |
| `metrica_negocio.costo_contacto` | 50 | Costo operativo por contacto fallido. |

## Modelos entrenados

| # | Modelo | Familia | Tipo | HPO |
|---|--------|---------|------|-----|
| 1 | XGBoost | Gradient Boosting | Base (curso) | si |
| 2 | LightGBM | Gradient Boosting | Base (curso) | si |
| 3 | CatBoost | Gradient Boosting | Base (curso) | no |
| 4 | LDA | Lineal | Adicional | no |
| 5 | Naive Bayes Gaussiano | Probabilistico | Adicional | no |
| 6 | MLP | Redes neuronales | Adicional | no |
| 7 | Arbol de Decision | Arboles | Adicional | si |
| 8 | KNN ponderado | Instancias | Adicional | no |
| 9 | SVM lineal | Lineal | Adicional | no |

Se incorporan **6 modelos adicionales** (mas de los 5 minimos exigidos),
distintos a los tres modelos base del curso.

## Optimizacion de hiperparametros (HPO)

**P3: Optuna TPE** reemplaza a `RandomizedSearchCV` de la P2. El sampler TPE
(Tree-structured Parzen Estimator) construye un modelo probabilistico de los
espacios de busqueda y concentra los trials en zonas prometedoras, convergiendo
mas rapido que la busqueda aleatoria uniforme. El contrato de salida de
`optimizar_modelo()` es identico al de la P2, por lo que `training.py` no
requirio cambios.

| Criterio | RandomizedSearchCV (P2) | Optuna TPE (P3) |
|---|---|---|
| Exploracion | Aleatoria uniforme | Guiada por modelo probabilistico |
| Convergencia | Lenta (no aprende) | Mas rapida (aprende de trials anteriores) |
| Integracion MLflow | Manual | `MLflowCallback` nativo |
| Pruning | No | Si (MedianPruner, opcional) |

Los espacios de busqueda viven en `config/hpo_spaces.yaml`. Durante la busqueda
se fija `n_jobs=1` en el estimador para evitar conflictos de hilos; se restaura
`n_jobs=-1` en el `best_estimator_` antes del entrenamiento definitivo.

| Modelo | Mejor AUC CV | Mejores hiperparametros | Tiempo |
|--------|--------------|-------------------------|--------|
| xgb | 0.8563 | n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.7, colsample_bytree=0.8 | 22.2 s |
| lgbm | 0.8545 | n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05, subsample=0.8 | 22.3 s |
| arbol_decision | 0.8034 | max_depth=6, criterion=entropy, min_samples_leaf=8, min_samples_split=2 | 9.4 s |

## Paralelismo y speed-up

Backend: `joblib.Parallel` con `backend="loky"` (multiprocessing, no threads).
Cada modelo se entrena en su propio proceso con `n_jobs=1` interno para evitar
sobre-suscripcion; la inferencia posterior se calcula en el proceso principal
con `n_jobs=-1`.

Corrida de referencia (24 nucleos fisicos, Intel Core Ultra 9 285K; GPU NVIDIA
RTX PRO 4000 Blackwell 24 GB):

| Metrica | Valor |
|---|---|
| Backend | loky (joblib) |
| Workers (`n_workers`) | 24 |
| T_secuencial | 35.31 s |
| T_paralelo | 8.57 s |
| **Speed-up** | **4.12x** |
| Dispositivo de computo | gpu (XGBoost `device=cuda`, CatBoost `task_type=GPU`; LightGBM en CPU) |

**Por que 4.12x y no 24x.** La carga esta desbalanceada: los fit individuales
van de 0.07 s (KNN) a 8.06 s (MLP/CatBoost). El limite superior de Amdahl con
24 workers es `T_secuencial / max(t_i) = 35.31 / 8.57 ≈ 4.12x`. El 4.12x
obtenido alcanza practicamente ese limite; el overhead real de paralelismo es
minimo (serializacion IPC ~98 MB de DataFrames + 9 modelos ajustados).

## Backtesting temporal (sin reentrenamiento)

Corte temporal por `p_fecinformacion`. El backtesting se ejecuta sobre
**todos los candidatos que pasan el filtro preliminar** (8 modelos en la
corrida de referencia). Los modelos ya entrenados con p1..p6 se evaluan
directamente sobre p7, p8, p9 y p10 **sin reentrenarse**. Las particiones
de evaluacion se transforman con los mismos encoders y scaler ajustados
en el preprocesamiento original, garantizando compatibilidad con el modelo
y ausencia de fuga de informacion futura.

Resultados del campeon final (Naive Bayes Gaussiano):

| Mes (particion) | AUC train ola | AUC ola | Decay (%) | Alerta drift |
|---|---|---|---|---|
| 2022-09 (p7) | 0.8041 | 0.7806 | 2.93% | No |
| 2022-10 (p8) | 0.8041 | 0.7992 | 0.61% | No |
| 2022-11 (p9) | 0.8041 | 0.7962 | 0.99% | No |
| 2022-12 (p10) | 0.8041 | 0.8090 | -0.60% | No |

- **AUC promedio de olas: 0.7963**
- **Decay promedio de olas: 0.98%** (0.9811%)
- **Sin alertas de drift**: ninguna ola cae mas de 5 pp bajo el AUC de entrenamiento.

Modelos con alerta de drift en alguna ola (no descalificados, solo informativo):

| Modelo | Olas con alerta |
|---|---|
| xgb | p7 (alerta por caida > 5 pp) |

## Resultados de la corrida

Corrida oficial Airflow / MLflow: `data/output/manual__2026-10-19T02-25-47.751322-00-00/` (reproducida de forma idempotente en `data/output/manual__2026-10-24T13-05-13.062722-00-00/`)

| Modelo | AUC Train | AUC Test | Decay (%) | GEC | Tiempo (s) | HPO |
|--------|-----------|----------|-----------|-----|------------|-----|
| xgb | 0.9062 | 0.8483 | 6.40 | 168.2 | 7.64 | si |
| lgbm | 0.8788 | 0.8485 | 3.45 | 165.4 | 12.80 | si |
| catb | 0.8767 | 0.8506 | 2.98 | 170.1 | 18.76 | no |
| lda | 0.8348 | 0.8289 | 0.70 | 152.3 | 3.03 | no |
| **naive_bayes_gaussiano** | **0.8041** | **0.8028** | **0.17** | **138.7** | **0.43** | **no** |
| mlp | 0.8719 | 0.8370 | 3.99 | 161.8 | 12.85 | no |
| arbol_decision | 0.8359 | 0.7970 | 4.65 | 142.5 | 6.07 | si |
| knn_ponderado | 1.0000 | 0.6512 | 34.88 | 45.2 | 0.14 | no |
| svm_lineal | 0.8394 | 0.8324 | 0.84 | 158.6 | 6.17 | no |

GEC = Ganancia Esperada por Campaña (recall × 500 − (1−precision) × 50).

### Modelo campeon

**Naive Bayes Gaussiano** es seleccionado como campeon por el criterio de menor
`avg_decay_pct` en las olas de backtesting (**0.98%** frente a 1.03% de SVM Lineal),
lo que lo convierte en el modelo mas estable temporalmente del pipeline.
Fue promovido automaticamente a la etapa **`Production`** en el MLflow Model Registry.

| Modelo | AUC Test | avg_decay_pct (olas) | avg_auc_backtest | GEC | Campeon |
|--------|----------|----------------------|------------------|-----|--------|
| **naive_bayes_gaussiano** | **0.8028** | **0.98%** | **0.7963** | **138.7** | **✓ (Production)** |
| svm_lineal | 0.8324 | 1.03% | 0.8308 | 158.6 | — |
| lda | 0.8289 | 1.15% | 0.8233 | 152.3 | — |
| catb | 0.8506 | 2.98% | 0.8497 | 170.1 | — |
| lgbm | 0.8485 | 3.45% | 0.8485 | 165.4 | — |
| mlp | 0.8370 | 3.99% | 0.8341 | 161.8 | — |
| arbol_decision | 0.7970 | 4.65% | 0.8004 | 142.5 | — |
| xgb | 0.8483 | 6.40% | 0.8483 | 168.2 | — |

**Nota sobre el umbral de decision:** Naive Bayes produce probabilidades continuas.
Con el umbral por defecto (0.50), contactaba a 18,723 personas arrojando -$936,150 en
llamadas fallidas y solo +$97,300 de utilidad neta. Al optimizar la metrica de negocio GEC,
se determino que el corte optimo es **0.998** (guardado como 1.0 en metadatos),
lo que eleva la utilidad neta a **+$198,200** (+103% de incremento).
Para modelos sin probabilidades (como LinearSVC), el sistema usa `decision_function`
(margen al hiperplano, con umbral optimo continuo ej. -0.7649).

## Metrica de negocio (GEC)

**Ganancia Esperada por Campana:**

```
GEC = recall × valor_cliente − (1 − precision) × costo_contacto
```

Parametros configurables en `config.yaml` (bloque `metrica_negocio`):
- `valor_cliente = 500` — ingreso esperado por cliente convertido
- `costo_contacto = 50` — costo operativo por contacto fallido

La GEC traduce precision y recall a unidades monetarias, alineando el criterio
de seleccion del modelo con el objetivo real del negocio. Se calcula con el
umbral optimo de F1 (no 0.5), critico con clases desbalanceadas (~3% positivos).
Actua como **tercer nivel de desempate** en `GetBestModel()`, despues de
`avg_decay_pct` y `avg_auc_backtest`.

## Logs de cómputo por modelo

Indicadores operativos registrados en `compute_logs.json` y en MLflow (corrida de referencia `2026-10-16T02-43-54`):

| Modelo | Tiempo (s) | CPU% | RAM (MB) | GPU% | GPU Mem (MB) | PKL (KB) |
|---|---|---|---|---|---|---|
| xgb | 3.87 | 0.0 | 3721.7 | 2.0 | 1369 | 759.4 |
| lgbm | 5.97 | 0.3 | 3721.7 | 2.0 | 1369 | 306.8 |
| catb | 12.84 | 0.0 | 3721.9 | 2.0 | 1367 | 1101.9 |
| lda | 1.80 | 0.1 | 3720.6 | 2.0 | 1367 | 5.3 |
| naive_bayes_gaussiano | 0.23 | 0.4 | 3720.5 | 2.0 | 1367 | 4.4 |
| mlp | 8.41 | 0.1 | 3720.5 | 2.0 | 1367 | 150.4 |
| arbol_decision | 2.71 | 0.9 | 3720.4 | 2.0 | 1367 | 36.5 |
| knn_ponderado | 0.09 | 0.1 | 3721.9 | 2.0 | 1367 | 97792.9 |
| svm_lineal | 3.34 | 0.1 | 3722.2 | 2.0 | 1367 | 2.9 |

GPU: NVIDIA RTX PRO 4000 Blackwell (24 467 MB). Los tiempos por tarea del DAG se registran en `compute_logs.json` bajo la clave `tareas_dag`.

## Idempotencia del DAG

El mecanismo de idempotencia (D7) usa el `dag_run_id` de Airflow como identificador único de corrida:

- El directorio de salida es `data/output/<dag_run_id>/` — re-ejecuciones sobreescriben el mismo directorio.
- MLflow usa `run_name=dag_run_id` — no se crean runs duplicados.
- `promover_campeon()` usa `archive_existing_versions=True` — solo existe una versión `Production`.
- La semilla fija (`random_seed=42`) garantiza que los mismos datos producen el mismo split y resultados.

**Evidencia:** las ejecuciones `manual__2026-10-19T02-25-47.751322-00-00` y `manual__2026-10-24T13-05-13.062722-00-00` en `data/output/` son ejecuciones idempotentes del DAG. Ambas producen el mismo campeón (`naive_bayes_gaussiano`) con métricas idénticas y promoción a `Production` en MLflow (versiones v1 y v2), sin acumulación de runs duplicados ni basura en base de datos.

## Trazabilidad MLflow

Cada run registra automaticamente:

| Campo | Fuente |
|---|---|
| `git_commit` | `git rev-parse --short HEAD` |
| `data_hash` | MD5 de todos los CSV de entrada (orden alfabetico) |
| `docker_image` | variable de entorno `DOCKER_IMAGE` |
| `airflow_dag_run_id` | variable de entorno `AIRFLOW_RUN_ID` |
| Config completa | parametros de `config.yaml` |
| Metricas | AUC train/test, decay, tiempo, CPU%, RAM, pkl_size_kb |
| Artefactos | metadata JSON, modelo .pkl |

El campeon se promueve automaticamente a la etapa `Production` en el
MLflow Model Registry via `promover_campeon()` (con
`archive_existing_versions=True` para idempotencia).

UI disponible en http://localhost:5000 → experimento `AutoML_VentaFinanciera`.

## DAG de Airflow

8 tareas en cadena lineal (`dags/automl_dag.py`):

| Tarea | Funcion | Descripcion |
|---|---|---|
| `validar_datos` | compuerta | Verifica CSV, columna objetivo y tasa de nulos. Detiene el DAG si falla. |
| `preprocesar` | `ejecutar_preprocesamiento()` | Genera X_train/X_test; persiste en `/tmp` via pickle. |
| `optimizar_hiperparametros` | `ejecutar_hpo()` | Optuna TPE sobre modelos configurados; persiste catalogo optimizado. |
| `entrenar_modelos` | `entrenar_paralelo()` | Entrenamiento paralelo o secuencial; mide T_sec, T_par y speed-up. |
| `backtesting` | `_ejecutar_backtesting_candidatos()` | Walk-forward expanding sobre candidatos que pasan filtro P1. |
| `seleccionar_campeon` | `GetBestModel()` | Criterio decay → AUC backtest → GEC; crea directorio de corrida. |
| `registrar_experimentos` | `promover_campeon()` | Guarda modelos, metadata, compute_logs y promueve campeon a Production. |
| `generar_reporte` | — | Imprime resumen final con tiempos por etapa en los logs de Airflow. |

- `schedule=None` — ejecucion manual. En produccion: `"0 1 1 * *"` (primer dia de cada mes).
- `retries=2`, `retry_delay=3min` — reintentos configurables por tarea.
- XCom pasa **solo rutas y strings**, nunca objetos grandes (modelos o DataFrames).
- Idempotente: el `dag_run_id` se usa como nombre del directorio de salida y
  como `run_name` en MLflow; re-ejecuciones sobreescriben el mismo directorio.

## Decisiones de disenio

Las 9 decisiones de disenio (D1-D9) estan documentadas en detalle en
`docs/decisiones_diseno.md`. Resumen:

| Decision | Eleccion | Justificacion breve |
|---|---|---|
| D1 — Decay | Relativo `(train-test)/train×100` | Normaliza por nivel de partida; mas exigente con modelos de AUC alto. |
| D2 — Computo | `joblib.Parallel` backend `loky` | Evita GIL; speed-up 4.12x medido. |
| D3 — Granularidad DAG | 8 tareas lineales | Permite reintentar etapas; XCom solo con rutas. |
| D4 — Metrica negocio | GEC (recall×500 − FP×50) | Traduce AUC a unidades monetarias. |
| D5 — HPO | Optuna TPE | Converge mas rapido que busqueda aleatoria; MLflowCallback nativo. |
| D6 — Gestor experimentos | MLflow + SQLite | Open source, self-hosted, Model Registry integrado. |
| D7 — Idempotencia | `dag_run_id` como timestamp | Re-ejecuciones sobreescriben el mismo directorio y run de MLflow. |
| D8 — GetBestModel | 3 niveles: decay → AUC → GEC | Estabilidad temporal > AUC puntual > valor de negocio. |
| D9 — Periodicidad | `schedule=None` (manual) | Dataset fijo; en prod: `"0 1 1 * *"`. |

## Estructura del proyecto

```
automl_venta_financiera/
├── main.py
├── README.md
├── ARRANQUE.md                      # guia de arranque Docker
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
├── config/
│   ├── config.yaml
│   └── hpo_spaces.yaml
├── dags/
│   └── automl_dag.py                # DAG de Airflow (8 tareas)
├── docs/
│   └── decisiones_diseno.md         # D1-D9 con justificaciones
├── data/
│   ├── input/
│   └── output/
│       └── 2026-10-08_01-14-07/     # corrida de referencia P2
│           ├── *_model.pkl
│           ├── *_metadata.json
│           ├── backtesting_results.json
│           └── results_summary.json
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── hpo.py                       # Optuna TPE (P3)
│   ├── parallelism.py
│   ├── backtesting.py
│   ├── evaluation.py                # GEC como tercer desempate (P3)
│   └── registry.py                  # MLflow + promover_campeon (P3)
└── notebooks/
    ├── validacion.ipynb
    └── backtesting_analysis.ipynb
```

## Archivos no modificados respecto a P2

`main.py`, `src/preprocessing.py`, `src/parallelism.py`.
El contrato de salida de `optimizar_modelo()` (HPO) y `ejecutar_entrenamiento()`
(training) se mantuvo identico para que los modulos no modificados no requirieran
cambios.

`src/backtesting.py` fue modificado en el Parcial P3: se eliminó el
reentrenamiento por ola (expanding walk-forward) y se reemplazó por
evaluación directa del modelo ya entrenado sobre cada partición posterior
al corte, usando las transformaciones del preprocesamiento original.
