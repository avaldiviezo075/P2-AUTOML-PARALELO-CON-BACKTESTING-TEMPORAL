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
4. **Seleccion preliminar P1** con `GetBestModel()` (criterios: AUC test >=
   `min_auc_test` y decay <= `max_decay_percent`).
5. **Backtesting walk-forward** (`src/backtesting.py`): se ejecuta sobre
   **todos los candidatos que pasan el filtro P1**. Cada ola i reentrena el
   modelo con p1..p_(cutoff+i) (ventana expandida) y evalua sobre p_(cutoff+i+1).
   El preprocesamiento se reajusta solo con los datos de entrenamiento de cada
   ola, sin fuga de informacion futura. Si el AUC de alguna ola cae mas de
   `drift_alert_threshold` (5 pp) bajo el AUC de entrenamiento de esa ola,
   se emite alerta de drift.
6. **Seleccion final del campeon** (`src/evaluation.py`): entre los candidatos
   sin `drift_severo`, se elige el de **menor `avg_decay_pct`** en las olas de
   backtesting (criterio §7). En caso de empate, gana el mayor `avg_auc_backtest`.
   Se registra `razon_cambio_campeon` si el campeon final difiere del preliminar.
7. **Registro de artefactos** (`src/registry.py`): modelos `.pkl`, metadata
   `.json` por modelo (con bloques `parallelism` y `backtesting`),
   `backtesting_results.json` y `results_summary.json`.

La semilla aleatoria, rutas y umbrales se configuran en `config/config.yaml`.

### Configuracion de la corrida

| Parametro | Valor | Justificacion |
|---|---|---|
| `random_seed` | 42 | Fija el split y los modelos para reproducibilidad. |
| `sample_fraction` | 0.10 | Muestra estratificada del 10% (288,415 de 2,884,150 filas). Conserva la proporcion del target por particion. |
| `test_size` | 0.30 | Division train/test 70/30 estratificada por `target` (train=201,890 / test=86,525). |
| `max_decay_percent` | 10.0 | Limite de sobreajuste: `decay = (AUC_train - AUC_test) / AUC_train * 100 <= 10%`. |
| `min_auc_test` | 0.55 | Piso de AUC en test para ser elegible. El filtro efectivo es el decay (solo KNN queda fuera con 34.88%). |
| `parallel` | true | Activa `src/parallelism.py` (tambien se fuerza con el flag `--parallel`). |
| `n_jobs` | -1 | Numero de workers de joblib: `-1` usa todos los nucleos disponibles (24). |
| `use_gpu` | auto | Detecta GPU via `nvidia-smi`; degrada silenciosamente a CPU si no hay tarjeta. |
| `backtest_train_cutoff` | 6 | Primera ola entrena con p1..p6 y evalua p7; olas siguientes expanden la ventana. |
| `drift_alert_threshold` | 5.0 | Caida maxima (pp) del AUC de una ola respecto al AUC de entrenamiento de esa ola. |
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
espacios de busqueda viven en `config/hpo_spaces.yaml`. Durante la busqueda
se fija `n_jobs=1` en el estimador para evitar conflictos de hilos con
XGBoost; se restaura `n_jobs=-1` en el `best_estimator_` antes del
entrenamiento definitivo, de modo que la medicion de speed-up no se ve
afectada.

| Modelo | Mejor AUC CV | Mejores hiperparametros | Tiempo |
|--------|--------------|-------------------------|--------|
| xgb | 0.8563 | n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.7, colsample_bytree=0.8 | 22.2 s |
| lgbm | 0.8545 | n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05, subsample=0.8 | 22.3 s |
| arbol_decision | 0.8034 | max_depth=6, criterion=entropy, min_samples_leaf=8, min_samples_split=2 | 9.4 s |

Impacto en test respecto a la P1 (mismo split y semilla):

| Modelo | AUC Test P1 | AUC Test P2 | Decay P1 (%) | Decay P2 (%) |
|--------|-------------|-------------|--------------|--------------|
| xgb | 0.8297 | 0.8503 | 13.10 (inhabilitado) | 4.05 |
| lgbm | 0.8446 | 0.8486 | 7.63 | 4.37 |
| arbol_decision | 0.7983 | 0.8048 | 4.00 | 2.58 |

El HPO no solo subio el AUC: **rescato al XGBoost**, que en la P1 tenia un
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
| T_secuencial | 35.31 s |
| T_paralelo | 8.57 s |
| **Speed-up** | **4.12x** |
| Dispositivo de computo | gpu (XGBoost `device=cuda`, CatBoost `task_type=GPU`; LightGBM continua en CPU) |

### Analisis tecnico del speed-up (punto extra)

**Metodologia.** `speed_up = T_secuencial / T_paralelo`, donde ambas ventanas
miden **exclusivamente el fit** de los 9 modelos sobre los mismos datos
(201,890 x 61 features): primero un for-loop sobre clones frescos del catalogo
(T_secuencial) y luego `joblib.Parallel` sobre el catalogo original
(T_paralelo). Las metricas (AUC train/test) se calculan en una fase posterior,
fuera del reloj.

**Por que 4.12x y no 24x.** La carga esta desbalanceada: los fit individuales
van de 0.07 s (KNN) a 8.06 s (MLP/CatBoost). El limite superior del speed-up
con 24 workers es `T_secuencial / max(t_i) = 35.31 / 8.57 ≈ 4.12x` (Amdahl
aplicado al modelo mas lento). El 4.12x obtenido alcanza practicamente ese
limite; el overhead real de paralelismo es minimo:

- **GIL:** Python ejecuta un hilo a la vez para codigo puro; por eso se usa
  multiprocessing (`loky`) y no `ThreadPool`. CPU-bound como el fit de
  scikit-learn no escala con threads.
- **Serializacion (IPC):** en T_paralelo se transfieren 9 DataFrames de ~98 MB
  a los workers y se devuelven 9 modelos ajustados. Este costo ya esta incluido
  en T_paralelo.
- **GPU:** XGBoost y CatBoost comparten la tarjeta durante la fase paralela,
  lo que añade algo de contencion.
- **Hilos por worker:** `n_jobs=1` dentro de cada modelo evita la
  sobre-suscripcion cuando todos los cores ya estan ocupados por los workers.

**Deteccion de GPU.** `detectar_gpu()` consulta `nvidia-smi`; con
`use_gpu: auto` la corrida corre en GPU si hay tarjeta y degrada
silenciosamente a CPU si no la hay. LightGBM instalado desde wheels de pip no
incluye soporte CUDA, por lo que se documenta su permanencia en CPU.

## Backtesting temporal (walk-forward expandido)

Corte temporal por `p_fecinformacion`. El backtesting se ejecuta sobre
**todos los candidatos que pasan el filtro P1** (8 modelos en esta corrida).
Cada ola i usa una ventana expandida: entrena con p1..p_(cutoff+i) y evalua
sobre p_(cutoff+i+1). El preprocesamiento (imputador, encoders, scaler) se
reajusta **solo** con los datos de entrenamiento de cada ola, sin fuga de
informacion futura.

Resultados del campeon final (SVM Lineal):

| Mes (particion) | AUC train ola | AUC ola | Decay (%) | Alerta drift |
|---|---|---|---|---|
| 2022-09 (p7) | 0.8379 | 0.8167 | 2.53% | No |
| 2022-10 (p8) | 0.8335 | 0.8347 | -0.14% | No |
| 2022-11 (p9) | 0.8335 | 0.8285 | 0.59% | No |
| 2022-12 (p10) | 0.8378 | 0.8404 | -0.31% | No |

- **AUC promedio de olas: 0.8301**
- **Decay promedio de olas: 0.67%**
- **Sin alertas de drift**: ninguna ola cae mas de 5 pp bajo el AUC de
  entrenamiento de esa ola.
- Resultados completos en `backtesting_results.json` de la corrida.
- El grafico AUC por ola esta en `notebooks/backtesting_analysis.ipynb`.

Modelos con alerta de drift en alguna ola (no descalificados, solo informativo):

| Modelo | Olas con alerta |
|---|---|
| xgb | p7 (5.05 pp) |
| lgbm | p7 (5.22 pp) |

Ninguno tiene `drift_severo` (alerta en **todas** las olas), por lo que todos
permanecen como candidatos para la seleccion final.

## Resultados de la corrida

Corrida de referencia: `data/output/2026-10-08_01-14-07/`

| Modelo | AUC Train | AUC Test | Decay (%) | Tiempo (s) | HPO |
|--------|-----------|----------|-----------|------------|-----|
| xgb | 0.8862 | 0.8503 | 4.05 | 2.61 | si |
| lgbm | 0.8874 | 0.8486 | 4.37 | 6.25 | si |
| catb | 0.8803 | 0.8511 | 3.32 | 8.06 | no |
| lda | 0.8348 | 0.8289 | 0.70 | 1.25 | no |
| naive_bayes_gaussiano | 0.8041 | 0.8028 | 0.17 | 0.34 | no |
| mlp | 0.8719 | 0.8370 | 3.99 | 7.29 | no |
| arbol_decision | 0.8261 | 0.8048 | 2.58 | 2.19 | si |
| knn_ponderado | 1.0000 | 0.6512 | 34.88 | 0.07 | no |
| **svm_lineal** | **0.8394** | **0.8324** | **0.84** | **3.45** | **no** |

### Modelo campeon

**SVM Lineal** es seleccionado como campeon por el criterio de §7: entre los
modelos que cumplen `decay <= 10%` y no tienen `drift_severo`, se elige el de
**menor decay promedio en las olas de backtesting**. SVM Lineal obtiene el
menor `avg_decay_pct` (0.67%), por encima de LDA (0.97%) y Naive Bayes (1.12%),
lo que lo convierte en el modelo mas estable temporalmente.

Comparacion de los candidatos principales por criterio §7:

| Modelo | AUC Test | avg_decay_pct (olas) | avg_auc_backtest | Campeon §7 |
|--------|----------|----------------------|------------------|------------|
| **svm_lineal** | **0.8324** | **0.67%** | **0.8301** | **✓** |
| lda | 0.8289 | 0.97% | 0.8233 | — |
| naive_bayes_gaussiano | 0.8028 | 1.12% | 0.7913 | — |
| mlp | 0.8370 | 1.49% | 0.8341 | — |
| arbol_decision | 0.8048 | 2.82% | 0.8004 | — |
| catb | 0.8511 | 2.92% | 0.8497 | — |
| xgb | 0.8503 | 3.48% | 0.8508 | — |
| lgbm | 0.8486 | 3.69% | 0.8497 | — |

> SVM Lineal tiene el menor avg_decay_pct (0.67%) entre los candidatos elegibles,
> lo que lo convierte en el modelo mas estable temporalmente segun el criterio §7.

**Nota sobre el umbral de decision:** LinearSVC no produce probabilidades
(`predict_proba` no disponible). El sistema usa `decision_function`, que
devuelve el margen al hiperplano (escala de −∞ a +∞). Con ~3% de positivos,
el corte optimo queda en el lado negativo del margen: **umbral = −0.7649**
(F1 = 0.2507). Esto es correcto y esperado; el campo `tipo_score_umbral:
"decision_function"` en `svm_lineal_metadata.json` documenta la escala. El
umbral por defecto equivalente para SVM es 0 (no 0.5 como en modelos
probabilisticos).

### Justificacion de negocio

El caso de uso busca priorizar clientes con mayor probabilidad de adquirir un
producto financiero. Tres argumentos respaldan la eleccion de SVM Lineal:

1. **Estabilidad temporal (criterio §7).** SVM Lineal tiene el menor decay
   promedio en backtesting (0.67%), lo que indica que su capacidad predictiva
   se mantiene consistente mes a mes. CatBoost tiene mayor AUC test puntual
   (0.8511) pero mayor variabilidad en backtesting (avg_decay_pct = 2.92%).
   Para un sistema de scoring en produccion, la estabilidad temporal es mas
   valiosa que el AUC maximo en un corte fijo.

2. **Umbral de decision optimo.** En lugar del umbral por defecto (0 en la
   escala del margen de SVM), el sistema calcula el umbral que maximiza el F1
   (−0.7649). En un contexto de campaña con respuesta baja (~3% de positivos),
   el umbral optimo permite capturar mas clientes potencialmente convertibles
   balanceando precision y recall.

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
activado el cuello de botella pasa a ser el modelo mas lento, no la suma de
todos.

**¿Y si queremos MLflow?** Toda la persistencia esta centralizada en
`src/registry.py` (`crear_directorio_corrida`, `guardar_modelo`,
`guardar_metadata`, `guardar_resumen`). Reemplazar el interior de esas
funciones por `mlflow.start_run()` / `mlflow.log_param()` /
`mlflow.log_metric()` / `mlflow.sklearn.log_model()` dejaria `main.py`,
`preprocessing.py`, `training.py` y `evaluation.py` sin cambios.

**CuML (RAPIDS).** No se usa porque RAPIDS solo esta disponible en Linux.
En Windows, la aceleracion GPU se logra via los backends nativos de XGBoost
(`device=cuda`) y CatBoost (`task_type=GPU`).

### Notebooks de validacion

- `notebooks/validacion.ipynb`: reproduce la misma corrida desde el navegador;
  detecta Google Colab o PC local, monta Drive solo en Colab y usa
  `data/input/` en local. Llama a las mismas funciones que `main.py`, de modo
  que no hay logica duplicada que pueda divergir.
- `notebooks/backtesting_analysis.ipynb`: grafica el AUC por ola del
  backtesting leido desde `backtesting_results.json` de la ultima corrida,
  con la linea del AUC de entrenamiento por ola, la linea horizontal del AUC
  promedio de entrenamiento y el umbral `drift_alert_threshold`.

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
│       └── 2026-10-08_01-14-07/    # corrida de referencia incluida en el repo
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
