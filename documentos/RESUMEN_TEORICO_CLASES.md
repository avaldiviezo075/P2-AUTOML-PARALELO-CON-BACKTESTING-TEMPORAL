# Resumen Teórico — MCD-402 MLOps (Clases 1 a 6)

---

## CLASE 1 — Introducción a MLOps y ciclo de vida de modelos

### ¿Qué es MLOps?
MLOps (Machine Learning Operations) es la disciplina que une el desarrollo de modelos de ML con su operación en producción. Nace de la misma necesidad que DevOps: los modelos no terminan cuando el científico de datos obtiene un buen AUC en su notebook — terminan cuando están funcionando de forma estable, monitoreable y reproducible en producción.

### ¿Por qué existe MLOps?
Sin MLOps, los modelos:
- Se entrenan una vez y nunca se actualizan
- No tienen trazabilidad (nadie sabe qué datos usó, qué versión del código, qué semilla)
- Se degradan silenciosamente (el mundo cambia, el modelo no)
- No se pueden auditar ni reproducir

### Ciclo de vida de un modelo ML
```
Datos → Preprocesamiento → Entrenamiento → Evaluación → Registro
   ↑                                                         ↓
Monitoreo ← Despliegue ← Infraestructura ← Experimentación ←
```

Cada etapa es un módulo del curso:
- S1-S3: Preprocesamiento, entrenamiento, AutoML
- S4-S6: Paralelismo, HPO, experimentación
- S9: Contenedores (Docker)
- S11-S13: Monitoreo en producción

### Relación con DevOps
DevOps automatiza el ciclo de software (CI/CD). MLOps hace lo mismo pero para modelos: automatiza el reentrenamiento, la evaluación, el registro y el despliegue. La diferencia clave es que los modelos tienen un componente adicional — los **datos** — que también cambian y deben versionarse.

### Principios fundamentales del curso
Un sistema MLOps debe ser:
- **Reproducible**: misma semilla + mismos datos = mismo resultado
- **Auditable**: cada corrida queda registrada con timestamp, versiones y métricas
- **Monitoreable en producción**: se puede detectar cuando el modelo se degrada

---

## CLASE 2 — Preprocesamiento y estructura del proyecto

### Estrategia de ML aplicada al caso de uso
Caso de uso: clasificación binaria para predecir si un cliente adquirirá un producto financiero. El objetivo no es solo el AUC — es generar **información prescriptiva**: ¿a qué clientes contactar primero?

### Buenas prácticas de estructura de proyecto
```
proyecto/
├── main.py          ← orquestador, sin lógica de negocio
├── config.yaml      ← todos los parámetros configurables
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── registry.py
├── data/
│   ├── input/       ← datos (no van al repo)
│   └── output/      ← corridas con timestamp
└── notebooks/       ← validación, no el entregable principal
```

**Regla clave**: `main.py` solo orquesta. Toda la lógica vive en `src/`. Esto permite reutilizar los módulos sin tocar el orquestador.

### Preprocesamiento — convenciones del profesor

El profesor establece estas convenciones explícitamente en el notebook `1. Preprocessing_ventas.ipynb`:

**Imputación de nulos:**
- Variables numéricas → rellenar con `0` ("ausencia = 0", criterio de negocio)
- Variables categóricas → rellenar con `"Otros"`

**Encoding:**
- Variables categóricas → `LabelEncoder` de scikit-learn

**Escalado:**
- `StandardScaler` ajustado **solo en train**, aplicado en test
- Esto evita fuga de información futura (data leakage)

**Columnas identificadoras:**
- Se excluyen antes de entrenar: `partition`, `tip_doc`, `key_value`, `codunicocli`, `prob_value_contact`, `fch_creacion`, `p_fecinformacion`
- Razón: son identificadores o variables exógenas, no features predictivas

**Split train/test:**
- Estratificado por `target` para mantener la proporción de positivos (~3.34%)
- Semilla fija desde `config.yaml` para reproducibilidad

### Registro de metadata
Por cada modelo se guarda:
- `ml_name`: nombre del algoritmo
- `performance`: AUC train, AUC test, decay (%), tiempo de entrenamiento
- `hyperparameters`: configuración con la que fue entrenado
- `library_versions`: versión de cada librería usada
- `timestamp`: fecha y hora en formato `YYYY-MM-DD HH:MM:SS`

El directorio de salida lleva timestamp (`YYYY-MM-DD_HH-MM-SS`) para que cada corrida quede versionada como unidad de experimento.

---

## CLASE 3 — AutoML y selección de modelos

### ¿Qué es AutoML?
AutoML automatiza la búsqueda y selección del mejor modelo para un problema dado. En este curso se construye desde cero — no se usan frameworks de AutoML automático (Optuna, TPOT, H2O, auto-sklearn, PyCaret están **prohibidos**).

### Evolución: Notebook → Script → AutoML
1. **Notebook**: exploración, no reproducible, no ejecutable desde terminal
2. **Script modular**: ejecutable con `python main.py`, reproducible, auditable
3. **AutoML**: el script itera sobre múltiples modelos automáticamente y selecciona el mejor

### No Free Lunch Theorem
No existe un modelo universalmente mejor. Por eso el AutoML prueba múltiples familias:
- Gradient Boosting (XGBoost, LightGBM, CatBoost)
- Lineales (LDA, SVM lineal)
- Probabilísticos (Naive Bayes)
- Redes neuronales (MLP)
- Árboles (Árbol de Decisión)
- Instancias (KNN)

### GetBestModel() — criterios de selección
Criterios mínimos (P1):
1. `decay <= max_decay_percent` (10%): `decay = (AUC_train - AUC_test) / AUC_train * 100`
2. `AUC_test >= min_auc_test` (0.55)
3. Entre los que cumplen: mayor AUC test

Criterio extendido (P2 — §7):
- Entre los candidatos que pasan el filtro P1 y no tienen drift severo
- Se elige el de **menor avg_decay_pct en las olas de backtesting** (más estable temporalmente)
- Desempate: mayor avg_auc_backtest

**¿Qué es avg_decay_pct en las olas?**
El backtesting tiene 4 olas. En cada ola el modelo se reentrena y se evalúa. El decay de cada ola es:
```
decay_ola = (AUC_train_ola - AUC_ola) / AUC_train_ola * 100
```
El `avg_decay_pct` es el promedio de esos 4 decays. Mide qué tan estable es el modelo mes a mes.

**¿Por qué este criterio y no simplemente mayor AUC test?**
En P1 ganarías CatBoost porque tiene mayor AUC test puntual. Pero en P2 la pregunta cambia: ¿cuál modelo es más estable en el tiempo?

| Modelo | AUC Test | avg_decay_pct olas |
|---|---|---|
| CatBoost | 0.8511 | 2.92% |
| **SVM Lineal** | **0.8324** | **0.67%** |
| LDA | 0.8289 | 1.02% |

SVM Lineal tiene menor AUC test que CatBoost, pero su decay promedio en las olas es 0.67% vs 2.92%. En producción el modelo corre **todos los meses** — prefiero un modelo que funcione consistentemente bien cada mes, que uno que tiene el mejor AUC en un corte fijo pero varía más mes a mes.

**El desempate:**
Si dos modelos tuvieran el mismo `avg_decay_pct`, gana el que tenga mayor `avg_auc_backtest` (mejor AUC promedio en las olas). En esta corrida no hubo empate — SVM ganó directamente.

### ¿Qué significa un decay del 8%?
Significa que el modelo pierde el 8% de su capacidad predictiva al pasar de datos de entrenamiento a datos nuevos (test). Es una medida de sobreajuste (overfitting). Un decay del 10% es el límite aceptable del curso.

### Métricas de ML y costo del error
- **AUC-ROC**: mide la capacidad discriminativa del modelo independientemente del umbral
- **Umbral de decisión**: en clasificación binaria desbalanceada (~3% positivos), el umbral por defecto (0.5) no es óptimo. El umbral óptimo maximiza el F1
- **Costo asimétrico**: falso negativo (no contactar a un cliente que sí compraría) es más costoso que falso positivo (contactar a alguien que no compra)

### Versionamiento de código
Cada corrida debe ser reproducible. Para eso:
- Semilla aleatoria fija en `config.yaml`
- `requirements.txt` con versiones exactas (`scikit-learn==1.4.2`, no `scikit-learn>=1.4`)
- Directorio de salida con timestamp

---

## CLASE 4 — Importancia del cómputo paralelo

### ¿Por qué importa el cómputo en Data Science?
Los modelos de ML son CPU-bound (o GPU-bound): el entrenamiento consume tiempo de procesador, no tiempo de espera (I/O). Esto los hace candidatos ideales para paralelización.

### Tipos de paralelismo
| Tipo | Mecanismo | Cuándo usar |
|---|---|---|
| Multithread | Múltiples hilos en una CPU | Tareas I/O-bound (esperar red, disco) |
| Multiprocessing | Múltiples procesos en múltiples CPUs | Tareas CPU-bound (cómputo pesado) |
| Distribuido | Múltiples máquinas | Datos que no caben en una máquina |

**Regla del profesor**: para entrenamiento de modelos ML (CPU-bound), usar **multiprocessing**, no threads. El GIL de Python impide que los threads ejecuten código Python en paralelo real.

### Speed-up
```
speed_up = T_secuencial / T_paralelo
```

El speed-up ideal con N workers sería N (ley de Amdahl). En la práctica es menor porque:
- La carga está desbalanceada (el modelo más lento dicta el tiempo total)
- Hay overhead de serialización (IPC: transferir datos entre procesos)
- Hay overhead de coordinación entre workers

**Límite superior real**: `T_secuencial / max(t_i)` donde `t_i` es el tiempo del modelo más lento.

En la corrida de referencia: `35.31 / 8.57 ≈ 4.12x` — exactamente el speed-up obtenido.

### Métricas de eficiencia
- **Speed-up**: cuánto más rápido es el paralelo vs. secuencial
- **Eficiencia**: `speed_up / n_workers` (qué fracción de los workers se aprovecha realmente)
- **Overhead**: tiempo extra por coordinar workers (serialización, IPC)

---

## CLASE 5 — Paralelismo en código + HPO

### Multiprocessing en Python — código del profesor

```python
import multiprocessing
import time

def main_task(n):
    return sum([i**2 for i in range(n)])

# Secuencial
start = time.time()
results = [main_task(i) for i in inputs]
print(f"Tiempo Secuencial: {time.time() - start:.4f} s")

# Paralelo
with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
    results = pool.map(main_task, inputs)
print(f"Tiempo Paralelo: {time.time() - start:.4f} s")
```

Resultado del profesor en Colab (2 CPUs): Secuencial 6.49s → Paralelo 5.92s.

### joblib vs multiprocessing
El proyecto usa `joblib.Parallel` en vez de `multiprocessing.Pool` porque:
- `joblib` tiene mejor integración con scikit-learn
- El backend `loky` maneja mejor la serialización de objetos complejos (modelos)
- API más limpia con `delayed()`

```python
from joblib import Parallel, delayed
resultados = Parallel(n_jobs=-1, backend="loky")(
    delayed(entrenar_modelo)(nombre, entrada, X_train, y_train)
    for nombre, entrada in catalogo.items()
)
```

### Pandas vs Dask vs Polars — resultados del profesor
El profesor demostró en clase con el dataset real (2,884,150 filas):

| Operación | Pandas | Dask | Polars |
|---|---|---|---|
| Lectura CSV | 48.06s | 0.09s (lazy) | 13.46s |
| groupby.mean() | 0.08s | 29.11s | — |

**Conclusión del profesor**: Dask es rápido en lectura (lazy evaluation) pero lento en cómputo real. Pandas es más rápido para operaciones sobre datos ya cargados en memoria. Polars es un punto intermedio.

### Sobre-suscripción
Ocurre cuando hay más hilos activos que núcleos disponibles. Con 24 workers y cada modelo usando `n_jobs=-1` internamente (24 hilos), habría 576 hilos compitiendo por 24 núcleos → context switching excesivo → más lento que secuencial.

**Solución**: fijar `n_jobs=1` dentro de cada modelo durante el entrenamiento paralelo.

### Pasos de optimización (según el profesor)
1. Optimizar con los mismos recursos — Multithread
2. Cambiar de lenguaje (Rust, C++) — especialización
3. Más procesadores — Multiprocessing (con costo de coordinación)
4. Organizar los datos (gobernanza, calidad, particionamiento)
5. Preprocesar scores — transformar inferencia RT en búsqueda RT

---

### HPO — Parámetros vs. Hiperparámetros

**Parámetros** (lo que el modelo aprende durante `.fit()`):
- Regresión Logística: coeficientes β
- Red Neuronal: pesos y sesgos de cada neurona
- Árbol de Decisión: puntos de corte en cada nodo
- **No los defines tú** — los define el algoritmo de optimización

**Hiperparámetros** (lo que tú defines antes de `.fit()`):
- `n_estimators`, `max_depth`, `learning_rate` en XGBoost
- Arquitectura de la red (número de capas, neuronas por capa)
- `n_neighbors` en KNN
- **Los defines tú** — la HPO busca la mejor combinación

### Algoritmos de búsqueda de HPO

**Grid Search**:
- Prueba todas las combinaciones posibles
- Exhaustivo pero exponencialmente lento
- 2×2×2 HPs = 8 combinaciones × 3 folds = 24 entrenamientos
- Resultado del profesor: 3.38s, AUC=0.9200

**Random Search**:
- Muestrea aleatoriamente del espacio de búsqueda
- `n_iter` iteraciones × `cv_folds` folds
- Sorprendentemente efectivo: los HPs más importantes se encuentran rápido
- Resultado del profesor: 9.44s, AUC=0.9140 (con espacio mucho más grande)
- **El que usa el proyecto**: `RandomizedSearchCV` con 20 iteraciones × 3 folds

**Bayesian Optimization**:
- Construye un modelo sustituto del espacio de búsqueda
- Decide inteligentemente qué probar a continuación
- Más eficiente que Random en menos iteraciones
- Resultado del profesor: 12.74s, AUC=0.9180

**Evolutionary (CMA-ES con Optuna)**:
- Usa selección natural: genera población, evalúa, combina los mejores, muta
- Puede descubrir combinaciones que un humano no pensaría
- Resultado del profesor: 22.94s, AUC=0.9140
- **Prohibido en el proyecto** (Optuna está en la lista de AutoML prohibidos)

### Impacto de los hiperparámetros en overfitting
El profesor demostró con XGBoost:

| Modelo | Config | Acc Train | Acc Test | Decay |
|---|---|---|---|---|
| A (simple) | n_estimators=2, max_depth=2 | 0.7937 | 0.7000 | underfitting |
| B (complejo) | n_estimators=500, max_depth=15 | 1.0000 | 0.9100 | overfitting |

Modelo B tiene Acc Train=1.0 (memoriza todo) pero Acc Test menor que un modelo más simple. El HPO busca el punto óptimo entre estos extremos.

---

## CLASE 6 — Entrenamiento paralelo y GPU

### Entrenamiento paralelo con joblib
El proyecto implementa exactamente lo que el profesor enseñó en `5. Entrenamiento paralelo.ipynb`:

```python
from joblib import Parallel, delayed

resultados = Parallel(n_jobs=-1, backend="loky")(
    delayed(_entrenar_uno)(nombre, entrada, X_train, y_train, usar_gpu, n_jobs_modelo=1)
    for nombre, entrada in catalogo.items()
)
```

Puntos clave:
- `backend="loky"`: multiprocessing, no threads (evita el GIL)
- `n_jobs=-1`: usa todos los núcleos disponibles
- `n_jobs_modelo=1`: dentro de cada worker, el modelo usa 1 hilo (evita sobre-suscripción)

### Medición del speed-up — metodología correcta
La medición debe ser justa: comparar **solo el fit**, no las métricas.

```
Fase 1 (medida):
  T_secuencial = for-loop sobre CLONES frescos del catálogo
  T_paralelo   = joblib.Parallel sobre el catálogo original

Fase 2 (NO medida):
  Calcular AUC train/test (fuera del reloj)
```

Si se incluyeran las métricas en la medición, KNN (que tarda mucho en inferencia sobre 200k filas) inflaría artificialmente T_paralelo.

### GPU — detección y configuración automática

```python
def detectar_gpu():
    resultado = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=5
    )
    return resultado.returncode == 0 and bool(resultado.stdout.strip())
```

Con `use_gpu: auto` en `config.yaml`:
- Si hay GPU → XGBoost usa `device=cuda`, CatBoost usa `task_type=GPU`
- Si no hay GPU → degrada silenciosamente a CPU
- LightGBM **siempre en CPU** (el wheel de pip no incluye soporte CUDA)

### CuML (RAPIDS) — por qué no se usa
RAPIDS solo está disponible en Linux. En Windows, la aceleración GPU se logra via los backends nativos de XGBoost y CatBoost. El proyecto documenta esto explícitamente.

---

## RESUMEN INTEGRADO — Flujo completo del pipeline P2

```
1. Carga datos (10 particiones CSV, 2,884,150 filas)
        ↓
2. Preprocesamiento
   - Excluir columnas_id
   - Imputar: numéricas→0, categóricas→"Otros"
   - LabelEncoder para categóricas
   - train_test_split estratificado (70/30, seed=42)
   - StandardScaler fit solo en train
        ↓
3. HPO (RandomizedSearchCV, 20 iter × 3 folds)
   - Modelos: xgb, lgbm, arbol_decision
   - Espacios en hpo_spaces.yaml
   - n_jobs=1 en estimador durante HPO
        ↓
4. Entrenamiento paralelo (joblib.Parallel, loky, 24 workers)
   - n_jobs=1 interno por modelo (evita sobre-suscripción)
   - GPU para XGBoost y CatBoost si disponible
   - Mide T_secuencial y T_paralelo → speed_up
        ↓
5. Backtesting walk-forward expandido
   - Solo sobre candidatos que pasan filtro P1
   - cutoff=6: entrena p1-p6, evalúa p7; luego p1-p7→p8; etc.
   - Preprocesamiento reajustado solo con datos de train de cada ola
   - Alerta drift si decay_pp > 5pp en alguna ola
        ↓
6. GetBestModel (§7)
   - Filtra: decay≤10% y AUC_test≥0.55
   - Excluye: drift_severo (todas las olas alertan)
   - Ordena: menor avg_decay_pct (más estable)
   - Desempate: mayor avg_auc_backtest
        ↓
7. Registro de artefactos
   - .pkl por modelo
   - .json metadata extendida (parallelism + backtesting)
   - backtesting_results.json
   - results_summary.json
```

## PREGUNTAS FRECUENTES DE SUSTENTACIÓN

**¿Por qué usar multiprocessing y no threads?**
El GIL (Global Interpreter Lock) de Python impide que múltiples threads ejecuten código Python en paralelo real. Para tareas CPU-bound como el entrenamiento de modelos, se necesita multiprocessing (procesos separados con su propio intérprete).

**¿Qué es el GIL?**
Es un mutex en CPython que solo permite que un thread ejecute bytecode Python a la vez. Fue diseñado para simplificar la gestión de memoria. Para paralelismo real en CPU, la solución es multiprocessing.

**¿Por qué el speed-up es 4.12x y no 9x (9 modelos)?**
Porque la carga está desbalanceada. El modelo más lento (MLP/CatBoost, ~8s) dicta el tiempo total del paralelo. Los otros 8 modelos terminan antes y esperan. El límite teórico es `T_sec / max(t_i) = 35.31 / 8.57 ≈ 4.12x`.

**¿Qué es RandomizedSearchCV y por qué se usa en vez de GridSearch?**
RandomizedSearchCV muestrea aleatoriamente del espacio de búsqueda durante `n_iter` iteraciones. GridSearch prueba todas las combinaciones posibles, lo que crece exponencialmente. Con 20 iteraciones, RandomSearch explora un espacio mucho más grande que GridSearch en el mismo tiempo.

**¿Qué es el backtesting walk-forward expandido?**
Es una técnica de validación temporal que simula cómo se comportaría el modelo en producción mes a mes. En cada ola, el modelo se reentrena con todos los datos disponibles hasta ese mes y se evalúa en el mes siguiente. La ventana se expande (no es rolling) para aprovechar todos los datos históricos.

**¿Por qué el preprocesamiento se reajusta en cada ola del backtesting?**
Para evitar fuga de información futura (data leakage). Si el scaler se ajustara con datos futuros, el modelo "vería" información que no tendría disponible en producción. Cada ola ajusta su propio scaler/encoders solo con los datos de entrenamiento de esa ola.

**¿Qué es drift?**
Degradación del rendimiento del modelo a lo largo del tiempo, causada por cambios en la distribución de los datos (concept drift) o en las relaciones entre variables (data drift). En el backtesting, se detecta cuando el AUC de una ola cae más de 5pp bajo el AUC de entrenamiento de esa misma ola.

**¿Qué son pp (puntos porcentuales)?**
pp = puntos porcentuales. Es la diferencia absoluta entre dos porcentajes, no un cambio relativo.
```
AUC_train_ola = 0.8379  →  83.79%
AUC_ola       = 0.8167  →  81.67%
Diferencia    = 83.79% - 81.67% = 2.12 pp
```
Decir "cayó 5%" es ambiguo (¿5% de qué?). Decir "cayó 5pp" es preciso: el AUC bajó 5 unidades absolutas, de por ejemplo 0.84 a 0.79. Por eso el umbral se expresa en pp.

**¿Decay y drift son lo mismo?**
No. Son métricas independientes que miden cosas distintas:

- **Decay** → mide sobreajuste (overfitting). Compara AUC_train vs AUC_test en el mismo momento. ¿Qué tan bien generaliza el modelo a datos que no vio durante el entrenamiento?
```
decay = (AUC_train - AUC_test) / AUC_train * 100
```
- **Drift** → mide degradación en el tiempo. Compara el modelo entrenado hasta el mes T vs datos del mes T+1. ¿Qué tan bien se mantiene el modelo cuando el mundo cambia mes a mes?
```
decay_pp = (AUC_train_ola - AUC_ola) * 100
```

Analogía: el decay es un estudiante que en el examen le va peor que en los simulacros (sobreajuste). El drift es ese mismo estudiante que pasó bien el examen de marzo, pero en diciembre el temario cambió y ya no le va tan bien (el mundo cambió, el modelo no).

| Concepto | Dónde se calcula | Umbral | Quién falla en tu corrida |
|---|---|---|---|
| Decay | train vs test (split 70/30) | ≤ 10% | KNN (34.88%) |
| Drift | ola_train vs ola_eval (backtesting) | ≤ 5pp | XGBoost p7 (5.05pp), LightGBM p7 (5.22pp) |

Un modelo puede tener bajo decay pero alto drift, o viceversa. Son problemas distintos.

**¿Qué es drift severo?**
Drift severo ocurre cuando TODAS las olas del backtesting tienen alerta de drift (superan los 5pp). Un modelo con drift en solo algunas olas sigue siendo candidato. Uno con drift en todas las olas se descalifica en GetBestModel().
```
Drift normal  → alguna ola supera 5pp  → drift_alert=True,  drift_severo=False
Drift severo  → TODAS las olas > 5pp   → drift_alert=True,  drift_severo=True → descalificado
```
En la corrida de referencia: XGBoost y LightGBM tuvieron alerta solo en p7 (5.05pp y 5.22pp respectivamente) → drift normal, siguen como candidatos. Ningún modelo tuvo drift severo.

**¿Por qué SVM Lineal es el campeón y no CatBoost (que tiene mayor AUC test)?**
Porque el criterio §7 prioriza estabilidad temporal sobre AUC puntual. SVM Lineal tiene avg_decay_pct=0.67% en backtesting vs. CatBoost con 2.92%. Para un sistema de scoring en producción que se ejecuta mes a mes, la estabilidad es más valiosa que el AUC máximo en un corte fijo.

**¿Qué pasa si agregas un modelo nuevo al sistema?**
Solo se agrega una entrada en el diccionario de `construir_modelos()` en `training.py`. El resto del pipeline (HPO, paralelismo, backtesting, GetBestModel, registry) itera sobre el diccionario automáticamente — no hay que tocar nada más.

**¿Cómo escalaría el sistema a MLflow?**
Toda la persistencia está centralizada en `registry.py`. Reemplazar el interior de `guardar_modelo()`, `guardar_metadata()` y `guardar_resumen()` por llamadas a `mlflow.start_run()`, `mlflow.log_param()`, `mlflow.log_metric()` y `mlflow.sklearn.log_model()` dejaría `main.py`, `preprocessing.py`, `training.py` y `evaluation.py` sin cambios.
