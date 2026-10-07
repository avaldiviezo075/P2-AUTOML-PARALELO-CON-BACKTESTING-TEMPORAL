# AutoML — Venta Financiera

Sistema AutoML desde cero para predecir la adquisicion de un producto
financiero (clasificacion binaria). Practica 2 del curso MLOps (MCD-402):
**AutoML paralelo con backtesting temporal**, sobre la base de la Practica 1.

El pipeline ejecuta preprocesamiento, optimizacion de hiperparametros (HPO),
entrenamiento **paralelo** de 9 modelos con deteccion automatica de GPU,
backtesting walk-forward por mes y seleccion de modelo campeon mediante
`GetBestModel()`, persistiendo metadata extendida (paralelismo + backtesting)
en JSON por modelo.

---

## Instalacion

```bash
pip install -r requirements.txt
```

Requiere Python 3.10-3.13 (la entrega se ejecuto con Python 3.11). Las
versiones estan fijadas con `==` exacto para garantizar reproducibilidad.
**No se agregaron dependencias nuevas** respecto a la P1: el HPO usa
`RandomizedSearchCV` de scikit-learn y el paralelismo usa `joblib` (ya
presente como dependencia de scikit-learn).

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

Tambien se acepta un archivo unico (`train.csv`) en `--input`.

> Los archivos CSV **no** se incluyen en el repositorio. Descargarlos
> del Drive del curso.

## Ejecucion

Comando de referencia de la practica:

```bash
python main.py --input data/input/train.csv --config config/config.yaml
python main.py --input data/input/train.csv --config config/config.yaml --parallel
```

Comando ejecutado en esta entrega (con las 10 particiones del dataset):

```bash
python -u main.py --input data/input --config config/config.yaml --parallel
```

`--input` acepta tanto un directorio (concatena todas las particiones `.csv`
que encuentre) como la ruta a un archivo CSV. El flag `--parallel` activa el
entrenamiento paralelo con precedencia sobre `config.yaml`. Los artefactos se
guardan en `data/output/YYYY-MM-DD_HH-MM-SS/`.

Flujo interno del pipeline (extension de la P1):

1. **Preprocesamiento** (`src/preprocessing.py`): carga, exclusion de columnas
   identificadoras, imputacion de nulos, encoding de categoricas, escalado y
   division train/test estratificada.
2. **HPO** (`src/hpo.py`): `RandomizedSearchCV` (20 iteraciones, 3 folds) sobre
   los modelos configurados en `hpo.modelos`, con los espacios definidos en
   `config/hpo_spaces.yaml`. El mejor estimador reemplaza al modelo base antes
   del entrenamiento definitivo.
3. **Entrenamiento paralelo o secuencial** (`src/training.py` +
   `src/parallelism.py`): `joblib.Parallel` con backend `loky`, deteccion de
   GPU (`nvidia-smi`) y configuracion automatica de XGBoost (`device=cuda`) y
   CatBoost (`task_type=GPU`). Mide y reporta el speed-up (ver seccion
   dedicada). El modo secuencial (`parallel: false`) conserva el
   comportamiento de la P1.
4. **Seleccion preliminar** con `GetBestModel()` (criterios P1: AUC test +
   decay <= 10%).
5. **Backtesting walk-forward** (`src/backtesting.py`): reentrena el modelo en
   las particiones p1..p6 (entrenamiento independiente: imputacion, encoders y
   scaler se reajustan **solo** con esos datos, sin fuga de los meses futuros)
   y evalua las olas p7..p10. Si el AUC de alguna ola cae mas de
   `drift_alert_threshold` (5 pp) bajo el AUC de entrenamiento, se emite
   alerta de drift.
6. **Seleccion final del campeon** revalidada con la estabilidad de
   backtesting y **registro de artefactos** (`src/registry.py`): modelos
   `.pkl`, metadata `.json` por modelo (con bloques `parallelism` y
   `backtesting`), `backtesting_results.json` y `results_summary.json`.

La semilla aleatoria, rutas y umbrales se configuran en `config/config.yaml`.

### Configuracion de la corrida

| Parametro | Valor | Justificacion |
|---|---|---|
| `random_seed` | 42 | Fija el split y los modelos para que dos corridas con la misma config y hardware reproduzcan la misma tabla. |
| `sample_fraction` | 0.10 | Muestra estratificada del 10% (288,415 de 2,884,150 filas). Conserva la proporcion del target por particion y mantiene los artefactos manejables: el `.pkl` de KNN ponderado pesa ~95 MB con 10%. |
| `test_size` | 0.30 | Division train/test 70/30 estratificada por `target` (train=201,890 / test=86,525). |
| `max_decay_percent` | 10.0 | Limite de sobreajuste que exige la practica: `decay = (AUC_train - AUC_test) / AUC_train * 100 < 10%`. |
| `min_auc_test` | 0.55 | Piso de AUC en test para ser elegible. Los 9 modelos lo superan; el filtro efectivo en esta corrida es el decay (solo KNN queda fuera con 34.88%). |
| `parallel` | true | Activa `src/parallelism.py` (tambien se fuerza con el flag `--parallel`). |
| `n_jobs` | -1 | Numero de workers de joblib: `-1` usa los 24 nucleos disponibles. |
| `use_gpu` | auto | `auto` detecta GPU via `nvidia-smi`; `true`/`false` fuerzan el modo. |
| `backtest_train_cutoff` | 6 | Entrena backtesting con p1..p6 (2022-03 a 2022-08) y evalua las olas p7..p10. |
| `drift_alert_threshold` | 5.0 | Caida maxima (pp) del AUC de una ola respecto al AUC de entrenamiento antes de alertar. |
| `hpo.n_iter` / `hpo.cv_folds` | 20 / 3 | 20 configuraciones aleatorias con validacion cruzada de 3 folds por modelo optimizado. |
| `output_dir` | `data/output` | Carpeta base; cada corrida crea su subcarpeta con timestamp. |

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

`RandomizedSearchCV` de scikit-learn (20 iteraciones x 3 folds, AUC como
metrica de scoring) sobre `hpo.modelos: [xgb, lgbm, arbol_decision]`. Los
espacios de busqueda viven en `config/hpo_spaces.yaml` (sin librerias extra).

| Modelo | Mejor AUC CV | Mejores hiperparametros | Tiempo |
|--------|--------------|-------------------------|--------|
| xgb | 0.8563 | n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.7, colsample_bytree=0.8 | 23.5 s |
| lgbm | 0.8545 | n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05, subsample=0.8 | 23.1 s |
| arbol_decision | 0.8034 | max_depth=6, criterion=entropy, min_samples_leaf=8, min_samples_split=2 | 10.0 s |

Impacto en test respecto a la P1 (mismo split y semilla):

| Modelo | AUC Test P1 | AUC Test P2 | Decay P1 (%) | Decay P2 (%) |
|--------|-------------|-------------|--------------|--------------|
| xgb | 0.8297 | 0.8503 | 13.10 (inhabilitado) | 4.05 |
| lgbm | 0.8446 | 0.8486 | 7.63 | 4.37 |
| arbol_decision | 0.7983 | 0.8048 | 4.00 | 2.58 |

El HPO no solo subio el AUC: **rescató al XGBoost**, que en la P1 tenia un
decay del 13.10% y por tanto no era elegible para campeon.

## Paralelismo y speed-up

Backend: `joblib.Parallel` con `backend="loky"` (multiprocessing, no threads).
Cada modelo se entrena en su propio proceso con `n_jobs=1` interno para evitar
sobre-suscripcion (24 workers x 24 hilos); la inferencia posterior se calcula
en el proceso principal con `n_jobs=-1`.

Corrida de referencia (24 nucleos fisicos, Intel Core Ultra 9 285K; GPU NVIDIA
RTX PRO 4000 Blackwell 24 GB):

| Metrica | Valor |
|---|---|
| Backend | loky (joblib) |
| Workers (`n_workers`) | 24 |
| T_secuencial | 41.22 s |
| T_paralelo | 10.02 s |
| **Speed-up** | **4.12x** |
| Dispositivo de computo | gpu (XGBoost `device=cuda`, CatBoost `task_type=GPU`; LightGBM continua en CPU) |

### Analisis tecnico del speed-up (punto extra)

**Metodologia.** `speed_up = T_secuencial / T_paralelo`, donde ambas ventanas
miden **exclusivamente el fit** de los 9 modelos sobre los mismos datos
(201,890 x 61 features): primero un for-loop sobre clones frescos del catalogo
(T_secuencial) y luego `joblib.Parallel` sobre el catalogo original
(T_paralelo). Las metricas (AUC train/test) se calculan en una fase posterior,
fuera del reloj: en la P1 original `KNN.predict_proba` sobre 201k x 201k filas
dominaba por completo la medicion y la comparacion dejaba de reflejar el costo
de entrenamiento.

**Por que 4.12x y no 24x.** La carga esta desbalanceada: los fit individuales
van de 0.06 s (KNN) a 9.54 s (CatBoost). El limite superior del speed-up con
24 workers es `T_secuencial / max(t_i) = 41.22 / 9.54 ≈ 4.32x` (Amdahl aplicado
al modelo mas lento, que secuencial o paralelamente no puede paralelizarse mas
alla de si mismo). El 4.12x obtenido alcanza el **95% de ese limite**; el 5%
restante es overhead real de paralelismo:

- **GIL:** Python ejecuta un hilo a la vez para codigo puro; por eso se usa
  multiprocessing (`loky`) y no `ThreadPool`. CPU-bound como el fit de
  scikit-learn no escala con threads.
- **Serializacion (IPC):** en T_paralelo se transfieren 9 DataFrames de ~98 MB
  a los workers y se devuelven 9 modelos ajustados (el de KNN pesa ~95 MB).
  Este costo ya esta incluido en T_paralelo; sin el, el speed-up seria mayor.
- **GPU:** XGBoost y CatBoost comparten la tarjeta durante la fase paralela
  (el secuencial los ejecuta uno tras otro), lo que añade algo de contencion.
- **Hilos por worker:** `n_jobs=1` dentro de cada modelo evita la
  sobre-suscripcion (24 procesos x 24 hilos) que degrada el rendimiento
  cuando todos los cores ya estan ocupados por los workers.

**Deteccion de GPU.** `detectar_gpu()` consulta `nvidia-smi`; con
`use_gpu: auto` la corrida corre en GPU si hay tarjeta y degrada
silenciosamente a CPU si no la hay (XGBoost y CatBoost envuelven su
configuracion GPU en try/except). LightGBM instalado desde wheels de pip no
incluye soporte CUDA, por lo que se documenta su permanencia en CPU.

## Backtesting temporal (walk-forward)

Corte temporal por `p_fecinformacion`: el modelo de backtesting se entrena
desde cero (nuevo imputador, encoders y scaler ajustados **solo** con
p1..p6 = 1,817,627 filas) y se evalua mes a mes sobre las olas futuras. El
preprocesamiento principal (p1..p10) jamas se reutiliza aqui: no hay fuga de
informacion futura.

Campeon evaluado (`auc_train` backtesting = 0.8572, umbral de drift = 5 pp):

| Mes (particion) | AUC | Decay (%) | Alerta drift |
|---|---|---|---|
| 2022-09 (p7) | 0.8390 | 2.13 | No |
| 2022-10 (p8) | 0.8540 | 0.38 | No |
| 2022-11 (p9) | 0.8519 | 0.62 | No |
| 2022-12 (p10) | 0.8616 | -0.51 | No |

- **AUC promedio de olas: 0.8516** (vs 0.8572 de entrenamiento).
- **Sin alertas de drift**: ninguna ola cae mas de 5 pp bajo el AUC de
  entrenamiento. La ultima ola (diciembre) incluso mejora ligeramente.
- Resultados completos en `backtesting_results.json` de la corrida, con una
  entrada por ola (`partition`, `auc`, `decay_pct`, `n_obs`, `drift_alert`).
- El grafico AUC por ola (con la linea del AUC de entrenamiento y el umbral
  de drift) esta en `notebooks/backtesting_analysis.ipynb`.

## Resultados de la corrida

Corrida de referencia: `data/output/2026-10-07_21-40-26/`

Con `random_seed: 42` y la misma config/hardware, una corrida nueva reproduce
esta tabla. (CatBoost corrio en GPU en esta entrega; en CPU su AUC difiere
levemente — en la P1, con CPU, fue 0.8457 — por los histogramas en GPU.)

| Modelo | AUC Train | AUC Test | Decay (%) | Tiempo (s) |
|--------|-----------|----------|-----------|------------|
| xgb | 0.8862 | 0.8503 | 4.05 | 1.73 |
| lgbm | 0.8874 | 0.8486 | 4.37 | 6.48 |
| **catb** | **0.8802** | **0.8513** | **3.27** | **9.54** |
| lda | 0.8348 | 0.8289 | 0.70 | 1.19 |
| naive_bayes_gaussiano | 0.8041 | 0.8028 | 0.17 | 0.19 |
| mlp | 0.8719 | 0.8370 | 3.99 | 8.06 |
| arbol_decision | 0.8261 | 0.8048 | 2.58 | 2.07 |
| knn_ponderado | 1.0000 | 0.6512 | 34.88 | 0.06 |
| svm_lineal | 0.8394 | 0.8324 | 0.84 | 3.09 |

### Modelo campeon

**CatBoost** es seleccionado como campeon: obtiene el mayor AUC en test
(0.8513) entre los modelos que cumplen `decay < 10%`, y ademas es estable en
backtesting (decay promedio de olas 0.65%, sin drift). El umbral de decision
optimo (F1 maximo) resultante es **0.1458**, con F1 = 0.2728. Este umbral
queda **persistido** (no solo impreso en consola) en dos archivos de la
corrida: `catb_metadata.json` (campos `umbral_decision_optimo`,
`f1_en_umbral_optimo`) y `results_summary.json` (bloque
`innovacion_umbral_optimo`), como evidencia auditable del criterio de
innovacion aplicado.

### Justificacion de negocio

El caso de uso busca priorizar clientes con mayor probabilidad de adquirir un
producto financiero. Tres argumentos respaldan la eleccion de CatBoost:

1. **Capacidad predictiva y estabilidad.** Ofrece el mejor equilibrio entre
   AUC de test (0.8513, el mas alto) y control de sobreajuste (decay 3.27%,
   inferior al umbral del 10%), confirmado por el backtesting sin drift en
   los 4 meses futuros. KNN ponderado (AUC train = 1.0) queda descartado por
   su decay del 34.9%, sintoma de memorizacion sin generalizacion.

2. **Umbral de decision optimo.** En lugar del umbral por defecto de 0.5, el
   sistema calcula el umbral que maximiza el F1 (0.1458). En un contexto de
   campaña con respuesta baja (~3% de positivos), un umbral fijo de 0.5
   rechazaria casi todos los prospectos; el umbral optimo permite capturar
   mas clientes potencialmente convertibles balanceando precision y recall.

3. **Costo de error asimetrico.** Falso negativo (no contactar a un cliente
   que si hubiera comprado) es mas costoso que un falso positivo (contactar a
   alguien que no compra, con costo de gestion acotado). Priorizar recall
   mediante el umbral optimo esta alineado con este costo de negocio.

## Decisiones de disenio

**¿Como se agrega un modelo nuevo?** Con una entrada en el diccionario que
devuelve `construir_modelos()` (`src/training.py`). El resto del pipeline no
se toca: `entrenar_y_evaluar()` itera sobre el diccionario, la fase paralela
mapea el mismo diccionario con `joblib.Parallel` y `GetBestModel()` evalua
cualquier lista de resultados. Si el modelo usa otra libreria, se agrega una
linea en `LIBRERIA_ESPECIFICA_POR_MODELO` (`src/registry.py`) para registrar
su version; si es compatible con GPU, una rama en
`_aplicar_gpu_a_modelo()` (`src/parallelism.py`).

**¿Y si queremos 1000 configuraciones por modelo?** El HPO actual ya
optimiza N configuraciones por modelo via `RandomizedSearchCV`; para 1000
variantes bastaria subir `hpo.n_iter` o reemplazar la estrategia por un grid
en `config/hpo_spaces.yaml`, manteniendo el mismo contrato de salida de
`resultados`. El costo es tiempo de entrenamiento; con el paralelismo ya
activado el cuello de botella pasa a ser el modelo mas lento (9.5 s), no la
suma de todos.

**¿Y si queremos MLflow?** Toda la persistencia esta centralizada en
`src/registry.py` (`crear_directorio_corrida`, `guardar_modelo`,
`guardar_metadata`, `guardar_resumen`). Reemplazar el interior de esas
funciones por `mlflow.start_run()` / `mlflow.log_param()` /
`mlflow.log_metric()` / `mlflow.sklearn.log_model()` dejaria `main.py`,
`preprocessing.py`, `training.py` y `evaluation.py` sin cambios.

### Notebooks de validacion

- `notebooks/validacion.ipynb`: reproduce la misma corrida desde el navegador;
  detecta Google Colab o PC local, monta Drive solo en Colab y usa
  `data/input/` en local. Llama a las mismas funciones que `main.py`, de modo
  que no hay logica duplicada que pueda divergir.
- `notebooks/backtesting_analysis.ipynb`: grafica el AUC por ola del
  backtesting leido desde `backtesting_results.json` de la ultima corrida,
  con la linea del AUC de entrenamiento y el umbral `drift_alert_threshold`.

## Estructura del proyecto

```
automl_venta_financiera/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── config.yaml
│   └── hpo_spaces.yaml
├── data/
│   ├── input/
│   └── output/
│       └── 2026-10-07_21-40-26/    # corrida de referencia incluida en el repo
│           ├── *_model.pkl
│           ├── *_metadata.json
│           ├── backtesting_results.json
│           └── results_summary.json
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── hpo.py
│   ├── parallelism.py
│   ├── backtesting.py
│   ├── evaluation.py
│   └── registry.py
└── notebooks/
    ├── validacion.ipynb
    └── backtesting_analysis.ipynb
```
