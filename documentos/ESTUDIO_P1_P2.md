# Guia de Estudio — P1 y P2 AutoML Venta Financiera

---

# P1 — AutoML desde cero

---

## ¿Que es el problema de negocio?

Tienes un banco con 2.8 millones de clientes. Cada mes lanzas una campaña para vender un producto financiero (seguro, tarjeta, credito). Llamar a todos cuesta dinero. El objetivo es construir una maquina que lea el historial de cada cliente y diga **"este va a comprar (1)"** o **"este no va a comprar (0)"**.

Eso se llama **clasificacion binaria**: solo hay dos respuestas posibles.

El dataset tiene 10 meses de datos (marzo a diciembre 2022). Cada fila es un cliente en un mes. La columna `target` dice si ese cliente compro (1) o no (0). Solo el 3.34% compro — el dataset esta **muy desbalanceado**, lo que hace el problema mas dificil.

---

## Fase 1 — Preprocesamiento (`preprocessing.py`)

### ¿Que problema resuelve?

Las maquinas de aprendizaje no entienden texto, no toleran valores vacios y se confunden cuando una variable vale 30 (edad) y otra vale 1,000,000 (saldo). El preprocesamiento convierte los datos crudos en algo que los algoritmos pueden procesar correctamente.

### Carga y consolidacion

El sistema recibe 10 archivos CSV (uno por mes). Los lee todos y los apila en un solo DataFrame de 2,884,150 filas x 69 columnas. Esto es importante porque los modelos necesitan ver **toda la historia** para aprender patrones generales, no solo un mes.

### Muestreo estratificado (10%)

Trabajar con 2.8M filas tarda mucho. Se toma el 10% — pero no al azar puro. Se usa **muestreo estratificado por `target`**: si en el total hay 3.34% de positivos, en la muestra tambien hay exactamente 3.34%. Esto garantiza que la proporcion del fenomeno que queremos predecir se conserva. Si tomaras al azar podrias terminar con 1% o 6% de positivos por pura suerte, y el modelo aprenderia mal.

Resultado: 288,415 filas con la misma distribucion que el total.

### Exclusion de columnas identificadoras

El sistema elimina exactamente estas 7 columnas definidas en `config.yaml` bajo `columnas_id`, antes de cualquier procesamiento:

**1. `partition`**
Etiqueta que indica de que archivo CSV viene la fila (p1, p2... p10). Si el modelo la ve, aprende "los clientes del archivo p7 compran mas" — eso no es un patron de negocio, es un artefacto del dataset. En produccion no existe ninguna columna "partition".

**2. `tip_doc`**
Tipo de documento de identidad. Es un identificador personal, no un comportamiento financiero. Puede tener valores unicos por cliente, lo que causaria memorizacion directa.

**3. `key_value`**
Clave unica del registro. Es literalmente el ID de la fila. Si el modelo la ve, aprende "la fila con key_value=X compro" — memorizacion pura, cero generalizacion.

**4. `codunicocli`**
Codigo unico del cliente. Identifica a la persona, no describe su comportamiento. En produccion llegaran clientes nuevos con codigos que el modelo nunca vio.

**5. `prob_value_contact`**
Probabilidad de contacto calculada por otro sistema externo. Esto es **fuga de informacion (data leakage)**: si esta columna ya contiene una prediccion de otro modelo sobre el mismo cliente, el modelo aprenderia a copiar esa prediccion en lugar de aprender los patrones reales. En produccion puede no estar disponible o estar calculada con datos futuros.

**6. `fch_creacion`**
Fecha de creacion del registro. Es una marca temporal administrativa, no un comportamiento del cliente. Puede correlacionar artificialmente con el target si ciertos meses tienen mas positivos — el modelo aprenderia "en marzo hay mas compradores" en lugar del perfil del cliente.

**7. `p_fecinformacion`**
Fecha de la particion mensual (formato YYYYMMDD). Esta columna es la que define el corte temporal del backtesting. Si el modelo la ve durante el entrenamiento, aprende "en diciembre 2022 hay mas compradores" — eso es memorizar el tiempo, no el perfil del cliente. En produccion el modelo debe funcionar en cualquier mes futuro.

El codigo que hace esto en `preprocessing.py`:
```python
def depurar_columnas(datos, columnas_id):
    presentes = [c for c in columnas_id if c in datos.columns]
    return datos.drop(columns=presentes, errors="ignore")
```
Primero verifica cuales de las 7 columnas realmente existen en el dataset (por si alguna no esta), y luego las elimina todas de golpe con `errors="ignore"` para no crashear si alguna falta.

### Imputacion de nulos

Despues de eliminar las 7 columnas identificadoras quedan 61 features + 1 target = 62 columnas. De esas 61 features, algunas tienen hasta **93.6% de valores vacios**. Los algoritmos no pueden operar con vacios — matematicamente no puedes sumar o comparar un "nada".

El codigo aplica **dos estrategias distintas** segun el tipo de columna:

```python
def imputar_nulos(datos, categoricas):
    for columna in datos.columns:
        if columna in categoricas:
            datos[columna] = datos[columna].fillna("Otros").astype(str)
        else:
            datos[columna] = pd.to_numeric(datos[columna], errors="coerce").fillna(0)
```

**Columnas numericas → se imputa con 0**

Las columnas numericas del dataset representan saldos, montos, cantidades de productos. Un valor vacio en "saldo de cuenta de ahorro" no significa que el cliente tiene saldo desconocido — significa que **no tiene cuenta de ahorro**. El 0 es semanticamente correcto: ausencia del producto = 0.

Además `pd.to_numeric(..., errors="coerce")` convierte primero cualquier texto que haya quedado en esa columna a numero, y si no puede convertirlo lo convierte a NaN, que luego se rellena con 0. Esto maneja columnas mixtas (texto + numero) sin crashear.

**¿Por que no imputar con la mediana?**

Si la mediana de "numero de productos activos" es 2, imputar con 2 a un cliente que tiene ese campo vacio le asignaria 2 productos cuando en realidad no tiene ninguno registrado. El 0 es la representacion correcta de "ausencia". La mediana seria incorrecta semanticamente para este dataset bancario.

**¿Por que no eliminar las columnas con muchos nulos?**

Una columna con 93.6% de nulos tiene informacion en el 6.4% restante. Si esos clientes que si tienen valor en esa columna son precisamente los que compran, eliminar la columna destruiria una senal predictiva valiosa. El sistema conserva todas las columnas y deja que los modelos de gradient boosting determinen si esa columna aporta o no — ellos tienen mecanismos internos para ignorar features poco informativas.

**Columnas categoricas → se imputa con "Otros"**

Las dos columnas categoricas del dataset son:
- `grp_campecs06m` — grupo de campana de los ultimos 6 meses
- `ent_1erlntcrallsfm01` — entidad del primer contacto

Un valor vacio en estas columnas significa que el cliente no tiene esa informacion registrada — no pertenece a ningun grupo de campana conocido. La categoria "Otros" captura exactamente eso: "existe pero no esta clasificado". Si imputaras con la moda (la categoria mas frecuente), estarias asignando al cliente una categoria que no le corresponde.

### Encoding de variables categoricas

De las 61 features, solo `grp_campecs06m` y `ent_1erlntcrallsfm01` son texto — el resto son numericas. Esto es tipico en un dataset bancario: la mayoria de las variables son saldos, montos, conteos y ratios, todos numericos por naturaleza.

Se aplica **LabelEncoder** a cada columna categorica:
```python
enc = LabelEncoder()
datos[columna] = enc.fit_transform(datos[columna].astype(str))
encoders[columna] = enc  # se guarda para reutilizar en produccion y backtesting
```

Por ejemplo si `grp_campecs06m` tiene valores `["A", "B", "C", "Otros"]`, el encoder los convierte a `[0, 1, 2, 3]`. El encoder se guarda en un diccionario para poder aplicar la misma transformacion en cada ola del backtesting — si en produccion llega una categoria nueva que el encoder nunca vio, se le asigna -1 en lugar de crashear.

### Escalado

Imagina que tienes "edad" (valores entre 18 y 80) y "saldo" (valores entre 0 y 10,000,000). Un algoritmo como SVM o KNN mide distancias entre puntos — si no escalas, el saldo domina completamente la distancia y la edad se vuelve irrelevante. Se aplica **StandardScaler**: resta la media y divide por la desviacion estandar, dejando todas las variables en la misma escala (media 0, desviacion 1).

Los modelos de arboles (XGBoost, LightGBM, CatBoost, Arbol de Decision) no necesitan escalado porque no miden distancias — hacen cortes. Pero se aplica a todos para mantener un pipeline uniforme.

### Split 70/30 estratificado

Se divide el dataset en dos partes:
- **70% train (201,890 filas)**: el modelo aprende con estos datos
- **30% test (86,525 filas)**: se evalua con datos que el modelo nunca vio

El split es **estratificado**: la proporcion de positivos (3.34%) se mantiene igual en train y en test. Si no fuera estratificado, por azar podria quedar todo el 3.34% en train y el test tendria 0% de positivos — la evaluacion seria inutil.

---

## Fase 2 — Entrenamiento (`training.py`)

### ¿Por que 9 modelos?

Ningun algoritmo es el mejor para todos los problemas. Esto se llama **No Free Lunch Theorem**: no existe un modelo universalmente superior. Entrenar varios y comparar es la practica estandar en AutoML. El sistema entrena 9 modelos de familias distintas para cubrir diferentes hipotesis sobre como se estructura el problema.

### XGBoost, LightGBM, CatBoost — Gradient Boosting

Los tres son de la misma familia: **arboles de decision en secuencia**. El primer arbol hace predicciones, comete errores. El segundo arbol aprende de esos errores. El tercero aprende de los errores del segundo. Y asi sucesivamente — cada arbol "corrige" al anterior. Al final sumas todas las predicciones.

La diferencia entre los tres es tecnica:
- **XGBoost**: el original, muy robusto, usa regularizacion L1/L2 para evitar sobreajuste
- **LightGBM**: crece los arboles hoja por hoja (leaf-wise) en lugar de nivel por nivel, lo que lo hace mas rapido con datasets grandes
- **CatBoost**: maneja variables categoricas de forma nativa sin necesidad de encoding previo, y usa ordered boosting para evitar fuga de informacion durante el entrenamiento

### LDA — Analisis Discriminante Lineal

Asume que los datos de cada clase (compro / no compro) siguen una distribucion normal y tienen la misma varianza. Encuentra la **combinacion lineal de variables** que maximiza la separacion entre las dos clases. Es el modelo mas simple y mas interpretable — si funciona bien, significa que el problema tiene estructura lineal.

### Naive Bayes Gaussiano

Aplica el **teorema de Bayes**: calcula la probabilidad de que un cliente compre dado sus caracteristicas. "Naive" porque asume que todas las variables son independientes entre si — lo cual es casi nunca cierto en la realidad, pero funciona sorprendentemente bien en muchos problemas. Es extremadamente rapido (0.34 segundos en esta corrida).

### MLP — Red Neuronal Multicapa

Tiene capas de neuronas conectadas. Cada neurona recibe entradas, las pondera, aplica una funcion de activacion no lineal y pasa el resultado a la siguiente capa. Puede aprender **patrones no lineales complejos** que los modelos lineales no pueden capturar. El costo es que necesita mas datos y mas tiempo de entrenamiento (7.29 segundos aqui).

### Arbol de Decision

Hace preguntas binarias en secuencia: "¿saldo > 50,000? → si → ¿edad > 35? → no → predice: no compra". Es el modelo mas interpretable de todos — puedes dibujar el arbol y explicarle a cualquier persona como llego a la decision. El riesgo es el sobreajuste: si el arbol crece demasiado, memoriza los datos de entrenamiento.

### KNN — K Vecinos mas Cercanos

No aprende un modelo explicito. Para predecir si un cliente nuevo compra, busca los K clientes mas similares en el historial y vota por mayoria. Si 4 de sus 5 vecinos mas cercanos compraron, predice que este tambien comprara. El problema es que con datos desbalanceados (3.34% positivos) los vecinos casi siempre son negativos, y ademas memoriza perfectamente el train (AUC_train = 1.0) pero generaliza mal (AUC_test = 0.65).

### SVM Lineal

Encuentra el **hiperplano** que separa compradores de no-compradores con el **margen maximo** posible. El margen es la distancia entre el hiperplano y los puntos mas cercanos de cada clase (los "vectores de soporte"). Maximizar el margen hace al modelo mas robusto ante datos nuevos. La version lineal es eficiente con datasets grandes y muchas variables.

---

## Fase 3 — Evaluacion y seleccion (`evaluation.py`)

### AUC-ROC como metrica

Con 3.34% de positivos, la **accuracy** es enganosa: un modelo que siempre predice "no compra" tiene 96.66% de accuracy pero es inutil. El **AUC-ROC** mide que tan bien el modelo separa las dos clases independientemente del umbral de decision. Un AUC de 0.5 es azar puro (tirar una moneda). Un AUC de 1.0 es perfeccion. En la practica, 0.80+ es muy bueno para este tipo de problema.

### Decay — deteccion de sobreajuste

```
decay = (AUC_train - AUC_test) / AUC_train * 100
```

Si el modelo tiene AUC_train = 0.95 y AUC_test = 0.70, el decay es 26.3%. Eso significa que el modelo **memorizo** los datos de entrenamiento pero no aprendio el patron real. En produccion, los datos siempre son nuevos — un modelo que memoriza es inutil.

El umbral es 10%: si el decay supera ese valor, el modelo queda descartado.

KNN tiene decay = 34.88% (AUC_train = 1.0, AUC_test = 0.65) — memorizo perfectamente pero no generaliza. Queda fuera.

### Umbral optimo de decision

Por defecto, los modelos clasifican como positivo si la probabilidad supera 0.5. Pero con 3.34% de positivos, ese umbral es demasiado alto — casi nadie supera 0.5 y el modelo no detecta compradores. El sistema busca el **umbral que maximiza el F1-score** en el conjunto de test, balanceando precision y recall.

Para SVM Lineal, que no produce probabilidades sino margenes (escala −∞ a +∞), el umbral optimo es −0.7649. Que sea negativo es correcto: con tan pocos positivos, el corte optimo queda del lado negativo del margen. El campo `tipo_score_umbral: "decision_function"` en el JSON documenta esto.

---

## Resultados P1 — Corrida `2026-09-22_20-38-56`

### Tabla completa de los 9 modelos

| Modelo | AUC Train | AUC Test | Decay (%) | Tiempo (s) | Pasa filtro |
|--------|-----------|----------|-----------|------------|-------------|
| xgb | 0.9548 | 0.8297 | 13.10 | 1.70 | ❌ decay > 10% |
| lgbm | 0.9143 | 0.8446 | 7.63 | 1.82 | ✅ |
| **catb** | **0.9225** | **0.8459** | **8.30** | **25.71** | **✅ CAMPEON** |
| lda | 0.8348 | 0.8289 | 0.70 | 1.34 | ✅ |
| naive_bayes_gaussiano | 0.8041 | 0.8028 | 0.17 | 0.18 | ✅ |
| mlp | 0.8719 | 0.8370 | 3.99 | 12.89 | ✅ |
| arbol_decision | 0.8316 | 0.7983 | 4.00 | 2.98 | ✅ |
| knn_ponderado | 1.0000 | 0.6512 | 34.88 | 0.05 | ❌ decay > 10% |
| svm_lineal | 0.8394 | 0.8324 | 0.84 | 3.04 | ✅ |

### Modelos descartados y por que

**KNN ponderado — descartado por decay = 34.88%**

KNN tiene AUC_train = 1.0 — perfeccion absoluta en entrenamiento. Eso es una señal de alarma, no de exito. Lo que paso es que KNN no aprende un modelo: simplemente memoriza todos los puntos de entrenamiento. Cuando le preguntas por un punto que ya vio, lo encuentra exactamente y acierta siempre. Pero cuando le preguntas por un punto nuevo (el test), busca los 7 vecinos mas cercanos y en un dataset con 3.34% de positivos, casi todos los vecinos son negativos — predice mal.

Sus hiperparametros en P1:
- `n_neighbors = 7` — busca los 7 vecinos mas cercanos
- `weights = "distance"` — los vecinos mas cercanos pesan mas
- `metric = "minkowski"` con `p=2` — distancia euclidiana

El decay = (1.0 - 0.6512) / 1.0 * 100 = **34.88%** — supera el umbral de 10% por mas de 3 veces. Descartado.

**XGBoost — descartado por decay = 13.10%**

XGBoost en P1 no tenia HPO — usaba los hiperparametros por defecto de la libreria (n_estimators=None, max_depth=None, learning_rate=None). Sin control de profundidad ni regularizacion ajustada, los arboles crecieron demasiado y memorizaron el train.

Sus hiperparametros en P1 (todos por defecto, sin HPO):
- `n_estimators = None` — usa el default interno
- `max_depth = None` — arboles sin limite de profundidad
- `learning_rate = None` — tasa de aprendizaje por defecto
- `eval_metric = "logloss"` — unico parametro configurado explicitamente

AUC_train = 0.9548 (muy alto, señal de sobreajuste), AUC_test = 0.8297.
Decay = (0.9548 - 0.8297) / 0.9548 * 100 = **13.10%** — supera el umbral de 10%. Descartado.

Esto es exactamente lo que el HPO de P2 resolvio: con los mejores hiperparametros (n_estimators=300, max_depth=4, learning_rate=0.05), el decay bajo a 4.05% y XGBoost fue rescatado.

### Los 7 candidatos elegibles y por que gana CatBoost

Despues de descartar KNN y XGBoost, quedan 7 modelos. El criterio P1 es simple: **mayor AUC test**.

| Posicion | Modelo | AUC Test | Razon |
|----------|--------|----------|-------|
| 1 | **catb** | **0.8459** | Mayor AUC test → CAMPEON |
| 2 | lgbm | 0.8446 | 0.0013 menos que catb |
| 3 | mlp | 0.8370 | Red neuronal, buen AUC pero mas lento (12.89s) |
| 4 | svm_lineal | 0.8324 | Muy estable (decay 0.84%) pero menor AUC |
| 5 | lda | 0.8289 | Modelo lineal simple, decay minimo (0.70%) |
| 6 | naive_bayes_gaussiano | 0.8028 | El mas rapido (0.18s), menor AUC |
| 7 | arbol_decision | 0.7983 | Menor AUC de los elegibles |

**CatBoost gana por 0.0013 de AUC sobre LightGBM** — una diferencia minima. Pero el criterio P1 es objetivo: mayor AUC test, sin importar estabilidad temporal ni velocidad.

Hiperparametros de CatBoost en P1 (sin HPO, solo los configurados explicitamente):
- `verbose = 0` — silencia los logs de entrenamiento
- `random_state = 42` — semilla para reproducibilidad
- Todo lo demas: valores por defecto de CatBoost (n_estimators=1000, learning_rate=0.03, depth=6)

CatBoost tardo **25.71 segundos** — el mas lento de todos. Eso es porque sin GPU en P1, CatBoost corre en CPU con sus 1000 arboles por defecto. En P2 con GPU (`task_type=GPU`) bajo a 8.06 segundos.

### Umbral optimo F1 del campeon P1

Una vez elegido CatBoost como campeon, el sistema calcula el umbral optimo. Este es el punto de innovacion de `GetBestModel()`.

**¿Por que no usar 0.5?**

Con 3.34% de positivos, si pones el umbral en 0.5, el modelo casi nunca predice "compra" porque las probabilidades de positivo raramente superan 0.5 en un dataset tan desbalanceado. El resultado seria: precision alta (cuando dice "compra" casi siempre acierta) pero recall muy bajo (se pierde la mayoria de los compradores reales).

**Como funciona el calculo en `evaluation.py`:**

```python
def umbral_optimo(modelo, X, y):
    puntajes, tipo_score = obtener_puntajes(modelo, X)  # predict_proba para CatBoost
    precision, recall, umbrales = precision_recall_curve(y, puntajes)
    f1 = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-12)
    indice = int(np.argmax(f1))
    return {"umbral": float(umbrales[indice]), "f1": float(f1[indice]), "tipo_score": tipo_score}
```

El sistema recorre todos los posibles umbrales de la curva precision-recall y calcula el F1 en cada uno. El F1 es la media armonica de precision y recall:

```
F1 = 2 * (precision * recall) / (precision + recall)
```

El F1 balancea los dos errores:
- **Falso positivo** (llamar a alguien que no iba a comprar) — costo de gestion acotado
- **Falso negativo** (no llamar a alguien que si iba a comprar) — perdida de venta, mas costoso

**Resultado para CatBoost en P1:**
- Umbral optimo = **0.1283** (no 0.5)
- F1 en ese umbral = **0.2584**
- Tipo de score = **probabilidad** (CatBoost tiene `predict_proba`)

El umbral bajo de 0.5 a 0.1283 porque con 3.34% de positivos, el modelo asigna probabilidades bajas a casi todos los clientes. El corte optimo esta en 0.1283: por encima de ese valor, el modelo dice "este cliente va a comprar". Un F1 de 0.2584 puede parecer bajo, pero es correcto para un problema con 3.34% de positivos — el maximo teorico de F1 con esa tasa de positivos es aproximadamente 0.50.

### Que queda guardado en los artefactos de P1

Cada modelo genera dos archivos en `data/output/2026-09-22_20-38-56/`:

**`catb_model.pkl`** — el objeto CatBoostClassifier completamente entrenado, serializado con pickle. Pesa varios MB. Se puede cargar con `joblib.load()` o `pickle.load()` y predecir directamente sin reentrenar.

**`catb_metadata.json`** — contiene:
```json
{
    "ml_name": "catb",
    "performance": {
        "auc_train": 0.9225,
        "auc_test": 0.8459,
        "decay_percent": 8.3043,
        "training_time_segs": 25.7074,
        "umbral_decision_optimo": 0.1283,
        "f1_en_umbral_optimo": 0.2584,
        "tipo_score_umbral": "probabilidad"
    },
    "hyperparameters": {"verbose": 0, "random_state": 42},
    "library_versions": {"catboost": "1.2.10", "scikit-learn": "1.9.0", ...},
    "timestamp": "2026-09-22 20:38:56"
}
```

Las versiones de libreria se guardan para garantizar reproducibilidad: si en 6 meses alguien intenta recargar el modelo con CatBoost 2.0, sabe que fue entrenado con 1.2.10 y puede haber incompatibilidades.

**`results_summary.json`** — tabla resumen de todos los modelos con el campeon identificado y el umbral optimo. Es el archivo que se lee primero para entender el resultado de una corrida sin abrir cada metadata individual.

---

## Fase 4 — Artefactos (`registry.py`)

### ¿Por que guardar el modelo en `.pkl`?

Entrenar un modelo tarda minutos u horas. Si cada vez que quieres hacer una prediccion tuvieras que reentrenar desde cero, seria inviable. El `.pkl` serializa el objeto Python completo (modelo + parametros aprendidos) en disco. Manana lo cargas en un segundo y predices directamente.

### ¿Por que guardar metadata en `.json`?

En produccion, con el tiempo, necesitas saber: ¿cuando se entreno este modelo? ¿con que datos? ¿que AUC tenia? ¿que version de XGBoost usaba? Sin esa informacion, no puedes auditar, reproducir ni comparar corridas. El JSON guarda todo eso de forma estructurada y legible.

---

---

# P2 — Extensiones en profundidad

---

## Extension 1 — HPO (`hpo.py`)

### ¿Que problema resuelve?

Cada modelo tiene **hiperparametros**: configuraciones que tu defines antes de entrenar y que el modelo no aprende por si solo. Por ejemplo, en XGBoost: ¿cuantos arboles construir? ¿que tan profundos? ¿que tan rapido aprender? La combinacion correcta puede hacer la diferencia entre AUC 0.83 y AUC 0.85.

### RandomizedSearchCV

La busqueda exhaustiva (probar todas las combinaciones posibles) es computacionalmente inviable — con 5 parametros y 10 valores cada uno son 100,000 combinaciones. **RandomizedSearchCV** prueba 20 combinaciones aleatorias del espacio de busqueda. Estudios empiricos muestran que con 20-60 iteraciones aleatorias se encuentra una configuracion cercana al optimo en la mayoria de los casos.

### Validacion cruzada de 3 folds

Para evaluar cada combinacion de hiperparametros sin usar el conjunto de test (que debe quedar intacto para la evaluacion final), se usa **cross-validation**: el conjunto de train se divide en 3 partes. Se entrena con 2 partes y se evalua con la tercera, rotando 3 veces. El AUC final es el promedio de las 3 evaluaciones. Esto da una estimacion mas robusta que una sola evaluacion.

### n_jobs=1 durante la busqueda

XGBoost internamente usa multiples hilos. Si RandomizedSearchCV tambien usa multiples procesos en paralelo, y cada proceso lanza multiples hilos, se produce **sobre-suscripcion**: mas hilos que nucleos disponibles, lo que causa contencion y puede crashear. Durante la busqueda se fija `n_jobs=1` en el estimador. Una vez encontrado el mejor estimador, se restaura `n_jobs=-1` para el entrenamiento definitivo.

### Impacto real

| Modelo | AUC Test P1 | AUC Test P2 | Decay P1 (%) | Decay P2 (%) |
|--------|-------------|-------------|--------------|--------------|
| xgb | 0.8297 | 0.8503 | 13.10 (descartado) | 4.05 |
| lgbm | 0.8446 | 0.8486 | 7.63 | 4.37 |
| arbol_decision | 0.7983 | 0.8048 | 4.00 | 2.58 |

El HPO no solo subio el AUC: **rescato al XGBoost**, que en la P1 tenia un decay del 13.10% y por tanto no era elegible para campeon.

---

## Extension 2 — Paralelismo (`parallelism.py`)

### ¿Por que no usar threads?

Python tiene el **GIL (Global Interpreter Lock)**: solo un hilo puede ejecutar codigo Python a la vez. Para codigo CPU-intensivo como el entrenamiento de modelos, los threads no dan paralelismo real — se turnan. La solucion es **multiprocessing**: procesos separados, cada uno con su propio interprete Python y su propio GIL.

### joblib con backend loky

`joblib.Parallel(backend="loky")` abre 9 procesos independientes. Cada proceso recibe una copia del dataset y un modelo, lo entrena, y devuelve el modelo ajustado. Los procesos se comunican con el proceso principal via **IPC (Inter-Process Communication)**: serializacion con pickle. Esto tiene un costo: transferir 9 DataFrames de ~98MB tarda algo. Ese costo ya esta incluido en T_paralelo = 8.57s.

### Metodologia de medicion del speed-up

Para medir el speed-up de forma justa, se mide **solo el fit** de los 9 modelos, excluyendo preprocesamiento, HPO y calculo de metricas:

- **T_secuencial**: for-loop sobre clones frescos de los modelos, uno por uno → 35.31s
- **T_paralelo**: joblib.Parallel sobre los modelos originales → 8.57s
- **Speed-up**: 35.31 / 8.57 = **4.12x**

Se usan clones frescos en T_secuencial para que ambas mediciones partan del mismo estado inicial y sean comparables.

### Por que 4.12x y no 9x

La ley de Amdahl aplicada a cargas desbalanceadas: el speed-up maximo teorico con N workers es `T_total / max(t_i)`. El modelo mas lento (CatBoost, 8.06s) define el piso. `35.31 / 8.06 ≈ 4.38x` es el maximo teorico. El 4.12x obtenido esta muy cerca — el overhead de serializacion y comunicacion entre procesos es minimo.

### GPU

`detectar_gpu()` ejecuta `nvidia-smi` en el sistema. Si detecta una tarjeta, configura:
- XGBoost: `device=cuda` → usa CUDA para el entrenamiento
- CatBoost: `task_type=GPU` → usa CUDA
- LightGBM: no tiene soporte CUDA en los wheels de pip para Windows → permanece en CPU

La GPU tiene miles de nucleos pequenos que pueden hacer operaciones matriciales en paralelo, lo que acelera especialmente los modelos de gradient boosting.

---

## Extension 3 — Backtesting walk-forward (`backtesting.py`)

### ¿Por que no basta con el AUC test del split 70/30?

El split 70/30 es un corte estatico: entrenas con datos de ciertos meses y evaluas con otros. Pero en produccion el modelo corre **mes a mes durante anos**. El comportamiento de los clientes cambia: crisis economicas, cambios de temporada, nuevos productos de la competencia. Un modelo que funciona bien en el corte estatico puede degradarse rapidamente en el tiempo real.

El backtesting simula exactamente eso: **¿como hubiera funcionado este modelo si lo hubieras desplegado mes a mes?**

### Ventana expandida (expanding window)

Con `backtest_train_cutoff = 6`:

```
Ola 1: train = p1+p2+p3+p4+p5+p6  →  evalua p7  (sep 2022)
Ola 2: train = p1+...+p7           →  evalua p8  (oct 2022)
Ola 3: train = p1+...+p8           →  evalua p9  (nov 2022)
Ola 4: train = p1+...+p9           →  evalua p10 (dic 2022)
```

Cada ola tiene mas datos de entrenamiento que la anterior. Esto simula la realidad: en produccion, cada mes que pasa tienes mas historia disponible para reentrenar.

### Sin fuga de informacion

En cada ola, el preprocesamiento (imputador, encoders, scaler) se **reajusta solo con los datos de entrenamiento de esa ola**. Si usaras el scaler ajustado con todos los datos (incluyendo los futuros), estarias usando informacion del futuro para normalizar el pasado — eso es **data leakage** y produce metricas artificialmente optimistas que no se replican en produccion.

### Alerta de drift

```
drift_alert = (auc_train_ola - auc_ola) * 100 > 5.0
```

Si en una ola el modelo tiene AUC_train = 0.887 pero AUC en el mes de evaluacion = 0.836, la caida es 5.05pp → alerta. Esto indica que la distribucion de los datos esta cambiando (**concept drift**): los patrones que el modelo aprendio ya no son tan validos para los datos nuevos.

La alerta es en **puntos porcentuales absolutos**, no en porcentaje relativo. La diferencia importa: si AUC_train = 0.60 y AUC_ola = 0.57, la caida relativa es 5% pero la absoluta es 3pp — no hay alerta. Si AUC_train = 0.90 y AUC_ola = 0.84, la caida relativa es 6.7% y la absoluta es 6pp — si hay alerta.

### drift_severo

Un modelo tiene `drift_severo = True` solo si **todas** las olas tienen alerta. En esta corrida, xgb y lgbm tienen alerta solo en p7 (la primera ola, con menos datos de entrenamiento) pero las olas siguientes son estables. No hay drift severo en ningun modelo — todos permanecen como candidatos.

### Resultados del campeon (SVM Lineal)

| Particion | AUC train ola | AUC ola | Decay (%) | Alerta |
|---|---|---|---|---|
| p7 (sep 2022) | 0.8379 | 0.8167 | 2.53% | No |
| p8 (oct 2022) | 0.8335 | 0.8347 | -0.14% | No |
| p9 (nov 2022) | 0.8335 | 0.8285 | 0.59% | No |
| p10 (dic 2022) | 0.8378 | 0.8404 | -0.31% | No |

- AUC promedio de olas: **0.8301**
- Decay promedio de olas: **0.67%**
- Sin alertas de drift en ninguna ola

---

## Extension 4 — Seleccion final §7 (`evaluation.py`)

### ¿Por que min avg_decay_pct y no max AUC test?

El AUC test del split 70/30 es una foto en un momento fijo. El `avg_decay_pct` de las olas de backtesting mide la **estabilidad temporal del modelo a lo largo de 4 meses consecutivos**. Para un sistema de scoring que va a correr en produccion todos los meses, la estabilidad es mas valiosa que el pico puntual.

CatBoost tiene AUC test = 0.8511 (el mas alto) pero avg_decay_pct = 2.92%. SVM tiene AUC test = 0.8324 pero avg_decay_pct = 0.67%. El criterio §7 elige SVM porque es el mas consistente en el tiempo.

### Comparacion de candidatos

| Modelo | AUC Test | avg_decay_pct | avg_auc_backtest | Campeon |
|--------|----------|---------------|------------------|---------|
| naive_bayes_gaussiano | 0.8028 | 0.62% | 0.7913 | — |
| **svm_lineal** | **0.8324** | **0.67%** | **0.8301** | **✓** |
| lda | 0.8289 | 1.02% | 0.8233 | — |
| arbol_decision | 0.8048 | 2.82% | 0.8004 | — |
| catb | 0.8511 | 2.92% | 0.8497 | — |

Naive Bayes tiene menor avg_decay_pct (0.62%) pero menor avg_auc_backtest (0.7913 vs 0.8301). El tiebreak por avg_auc_backtest aplica y SVM gana.

### Tiebreak por avg_auc_backtest

Si dos modelos tienen el mismo avg_decay_pct, gana el que tiene mayor AUC promedio en las olas. En esta corrida no hay empate exacto, pero el mecanismo esta implementado para el caso general.

### razon_cambio_campeon

Si el campeon preliminar de P1 (el de mayor AUC test entre los que pasan el filtro) es distinto al campeon final de P2 (el de menor avg_decay_pct), el sistema registra en el JSON la razon del cambio. Esto es trazabilidad: en produccion siempre debes poder explicar por que cambiaste de modelo.

---

## Resultados finales de la corrida (`data/output/2026-10-08_01-14-07/`)

| Modelo | AUC Train | AUC Test | Decay (%) | Tiempo (s) | HPO | Pasa P1 |
|--------|-----------|----------|-----------|------------|-----|---------|
| xgb | 0.8862 | 0.8503 | 4.05 | 2.61 | si | si |
| lgbm | 0.8874 | 0.8486 | 4.37 | 6.25 | si | si |
| catb | 0.8803 | 0.8511 | 3.32 | 8.06 | no | si |
| lda | 0.8348 | 0.8289 | 0.70 | 1.25 | no | si |
| naive_bayes_gaussiano | 0.8041 | 0.8028 | 0.17 | 0.34 | no | si |
| mlp | 0.8719 | 0.8370 | 3.99 | 7.29 | no | si |
| arbol_decision | 0.8261 | 0.8048 | 2.58 | 2.19 | si | si |
| knn_ponderado | 1.0000 | 0.6512 | 34.88 | 0.07 | no | **no** |
| **svm_lineal** | **0.8394** | **0.8324** | **0.84** | **3.45** | **no** | **si** |

**Campeon: SVM Lineal** — menor avg_decay_pct en backtesting (0.67%), criterio §7.

---

## Flujo completo del pipeline

```
10 CSV (2.8M filas)
    ↓
Preprocesamiento: limpieza, imputacion, encoding, escalado, split 70/30
    ↓
HPO: RandomizedSearchCV (20 iter, 3 folds) → mejores hiperparametros para xgb, lgbm, arbol
    ↓
Entrenamiento paralelo (joblib/loky, GPU): 9 modelos en simultaneo → speed-up 4.12x
    ↓
Filtro P1: AUC test >= 0.55 y decay <= 10% → 8 candidatos (KNN fuera)
    ↓
Backtesting walk-forward (4 olas, ventana expandida): evalua estabilidad temporal
    ↓
Seleccion §7: min avg_decay_pct entre candidatos sin drift_severo
    ↓
Campeon: SVM Lineal (avg_decay_pct = 0.67%, AUC promedio olas = 0.8301)
    ↓
Artefactos: .pkl + .json por modelo + backtesting_results.json + results_summary.json
```
