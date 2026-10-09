# Entrenamiento de Sustentacion — P1 y P2
## Formato: Pregunta del profesor → Tu respuesta exacta
## Basado en los notebooks reales de clase (Clase 1-6)

---

# BLOQUE 1 — PROBLEMA Y NEGOCIO (Clase 2)

**P: ¿Cual es el problema de negocio?**

Una entidad financiera quiere identificar que clientes tienen mayor probabilidad de adquirir un producto de tarjeta de credito. El modelo predice la variable binaria `target` (1 = compro, 0 = no compro) a partir de variables comportamentales, transaccionales y de riesgo. El modelo se ejecutara mensualmente sobre ~80,000 clientes y debe ser reproducible, auditable y monitoreable en produccion.

---

**P: ¿Por que usaron AUC-ROC y no accuracy?**

El dataset tiene ~3.34% de positivos — esta fuertemente desbalanceado. Un modelo que siempre predice "no compra" tiene 96.66% de accuracy pero es inutil. El AUC-ROC mide que tan bien el modelo separa las dos clases independientemente del umbral. Como dijo el profesor en clase: "Siempre tienen que elegir la metrica correcta en base al problema tecnico, el nivel de desbalance, y el efecto de la consecuencia de una mala prediccion."

---

**P: ¿Que significa un decay del 8%? ¿Es aceptable?**

Decay = (AUC_train - AUC_test) / AUC_train * 100. Un 8% significa que el modelo rinde 8% peor en datos nuevos que en los datos con que aprendio. El umbral del curso es 10% — un decay de 8% esta dentro del limite, es aceptable. CatBoost en P1 tiene decay = 8.30%, justo por debajo del limite.

---

**P: ¿Que pasa si todos los modelos superan el 10% de decay?**

`GetBestModel()` retorna `None`. El pipeline no crashea — imprime un mensaje de error. En la practica indicaria que todos los modelos estan sobreajustados y habria que revisar el preprocesamiento o reducir la complejidad de los modelos.

---

# BLOQUE 2 — PREPROCESAMIENTO (Clase 2, notebook `1. Preprocessing_ventas.ipynb`)

**P: ¿Por que excluyen esas columnas identificadoras?**

El profesor en clase definio `COLS_EXCLUIR = ['p_codmes', 'key_value', 'prob_value']`. Cada una tiene una razon:
- `key_value`: ID unico de fila — el modelo memorizaria IDs, no patrones
- `p_codmes` / `p_fecinformacion`: marca temporal — el modelo aprenderia "en diciembre hay mas compradores" en lugar del perfil del cliente
- `prob_value_contact`: probabilidad calculada por otro sistema externo — es **data leakage**, el modelo copiaria esa prediccion en lugar de aprender
- `partition`, `tip_doc`, `codunicocli`, `fch_creacion`: identificadores personales y administrativos sin valor predictivo

---

**P: ¿Por que imputan numericos con 0 y no con la mediana?**

El profesor lo explico en clase: "Variables numericas con nulos por criterio de negocio (ausencia = 0)." En un dataset bancario, un vacio en "saldo de cuenta de ahorro" no significa "saldo desconocido" — significa que el cliente no tiene esa cuenta. El 0 es semanticamente correcto. Si imputaras con la mediana le asignarias un saldo a alguien que no tiene esa cuenta.

---

**P: ¿Por que imputan categoricas con "Otros" y no con la moda?**

El profesor imputo: `df.ubigeo_buro = df.ubigeo_buro.fillna('Otros')`. Un vacio en una columna categorica como region o grupo de campana significa que el cliente no esta clasificado. "Otros" captura exactamente eso. Si imputaras con la moda le asignarias una categoria que no le corresponde.

---

**P: ¿Por que el scaler se ajusta solo con train?**

Si ajustaras el StandardScaler con train+test, la media y desviacion estandar calculadas incluirian informacion del test — eso es data leakage. El scaler debe aprender la escala solo del pasado (train) y aplicarla al futuro (test) sin haberlo visto. Lo mismo aplica en cada ola del backtesting.

---

**P: ¿Que hace `pd.to_numeric(..., errors="coerce")`?**

Convierte cualquier valor de la columna a numero. Si encuentra texto que no puede convertir (por ejemplo "N/A" como string), lo convierte a NaN en lugar de crashear. Luego ese NaN se rellena con 0. Maneja columnas mixtas sin que el pipeline falle.

---

**P: ¿Por que el muestreo es estratificado?**

Con 3.34% de positivos, si tomaras el 10% al azar puro podria quedar 1% o 6% de positivos por suerte. El muestreo estratificado por `target` garantiza que la proporcion se conserva exactamente en la muestra. El profesor uso `train_test_split(..., stratify=estratificar_por)`.

---

# BLOQUE 3 — MODELOS (Clase 3)

**P: ¿Por que eligieron esos 6 modelos adicionales?**

Elegimos modelos de familias distintas para cubrir diferentes hipotesis sobre la estructura del problema:
- **LDA**: hipotesis lineal con distribucion normal. Muy interpretable.
- **Naive Bayes**: hipotesis probabilistica. Extremadamente rapido (0.34s).
- **MLP**: captura patrones no lineales complejos.
- **Arbol de Decision**: el mas interpretable — puedes dibujar el arbol.
- **KNN**: no asume ninguna forma funcional, aprende por similitud.
- **SVM Lineal**: maximiza el margen de separacion, robusto con muchas variables.

---

**P: ¿Como integraron un modelo de sklearn en el diccionario del AutoML base?**

El diccionario `construir_modelos()` en `training.py` tiene esta estructura:
```python
"lda": {
    "modelo": LinearDiscriminantAnalysis(),
    "hiperparametros": {},
}
```
El resto del pipeline itera sobre ese diccionario sin saber que modelo es. `entrenar_y_evaluar()` llama `modelo.fit(X_train, y_train)`. Cualquier modelo con esos metodos funciona sin cambiar nada mas.

---

**P: ¿Por que KNN tiene AUC_train = 1.0?**

KNN no aprende un modelo explicito — memoriza todos los puntos de entrenamiento. Cuando le preguntas por un punto que ya vio, lo encuentra exactamente y acierta siempre. Pero con 3.34% de positivos, los 7 vecinos mas cercanos casi siempre son negativos — predice mal en test. Decay = 34.88%, descartado.

---

**P: ¿Por que LinearSVC no tiene predict_proba?**

LinearSVC optimiza directamente la funcion de perdida hinge. No calcula probabilidades — calcula el margen al hiperplano (valor de -inf a +inf). Usamos `decision_function` directamente, lo cual es valido para AUC. El campo `tipo_score_umbral: "decision_function"` en el JSON documenta la escala.

---

**P: ¿Que significa que el umbral optimo de SVM sea -0.7649?**

Con 3.34% de positivos, el modelo asigna margenes muy negativos a casi todos los clientes. El umbral -0.7649 dice: "si el margen es mayor que -0.7649, predice compra". Que sea negativo es correcto y esperado — no es un error.

---

# BLOQUE 4 — HPO (Clase 5, notebook `4. HPO_.ipynb`)

**P: ¿Que diferencia hay entre parametros e hiperparametros?**

El profesor lo explico en clase:
- **Parametros**: valores internos que el modelo aprende automaticamente durante `.fit()`. Ej: los coeficientes de regresion logistica, los pesos de una red neuronal, los puntos de corte de un arbol.
- **Hiperparametros**: valores externos que TU defines antes de entrenar. Ej: `n_estimators`, `max_depth`, `learning_rate`. La HPO es el proceso de encontrar la mejor combinacion de estos valores.

---

**P: ¿Por que usaron RandomizedSearchCV y no GridSearchCV?**

El profesor mostro en clase que GridSearch con 2 valores por parametro y 3 parametros = 8 combinaciones x 3 folds = 24 entrenamientos. Con espacios mas grandes es inviable. RandomizedSearchCV prueba N combinaciones aleatorias — con 20 iteraciones x 3 folds = 60 entrenamientos, encuentra una configuracion cercana al optimo en la mayoria de los casos.

---

**P: ¿Que impacto tuvo el HPO en XGBoost?**

En P1 sin HPO: AUC_test = 0.8297, decay = 13.10% — descartado. En P2 con HPO (n_estimators=300, max_depth=4, learning_rate=0.05): AUC_test = 0.8503, decay = 4.05% — elegible. El HPO no solo subio el AUC: **rescato a XGBoost**. El problema en P1 era que los hiperparametros por defecto no limitaban la profundidad de los arboles.

---

**P: ¿Por que fijan n_jobs=1 durante el HPO?**

XGBoost internamente usa multiples hilos. Si RandomizedSearchCV tambien lanza multiples procesos, y cada proceso lanza multiples hilos, se produce **sobre-suscripcion**: mas hilos que nucleos disponibles. Durante la busqueda se fija `n_jobs=1` en el estimador. Una vez encontrado el mejor estimador, se restaura `n_jobs=-1` para el entrenamiento definitivo.

---

# BLOQUE 5 — PARALELISMO (Clase 5, notebook `3. Paralelismo en DS_.ipynb`)

**P: ¿Por que no usan threads para el paralelismo?**

El profesor lo explico en clase: "Multi-thread solo sirve para actividades poco complejas (sin computo) como esperar un click del mouse. Multi-Processing explota todas las CPUs disponibles." Python tiene el GIL — solo un hilo puede ejecutar codigo Python a la vez. Para codigo CPU-intensivo como el entrenamiento de modelos, los threads no dan paralelismo real.

---

**P: ¿Como midieron el speed-up?**

`speed_up = T_secuencial / T_paralelo`. Medimos solo el fit de los 9 modelos:
- T_secuencial: for-loop sobre clones frescos → 35.31s
- T_paralelo: joblib.Parallel → 8.57s
- Speed-up: 35.31 / 8.57 = **4.12x**

Usamos clones frescos en T_secuencial para que ambas mediciones partan del mismo estado inicial.

---

**P: ¿Por que el speed-up es 4.12x y no 9x?**

Por la Ley de Amdahl con cargas desbalanceadas. El speed-up maximo es `T_total / max(t_i)`. El modelo mas lento es CatBoost con 8.06s. `35.31 / 8.06 ≈ 4.38x` es el maximo teorico. El 4.12x obtenido esta muy cerca — el overhead de serializacion (transferir DataFrames a los workers) es minimo.

---

**P: ¿Que es la sobre-suscripcion y como la evitan?**

Ocurre cuando hay mas hilos activos que nucleos disponibles. Con 24 workers y cada modelo usando `n_jobs=-1` internamente (24 hilos), tendriamos 576 hilos compitiendo por 24 nucleos. La solucion: fijamos `n_jobs=1` dentro de cada modelo durante el entrenamiento paralelo.

---

**P: ¿Como detectan la GPU?**

`detectar_gpu()` ejecuta `nvidia-smi` via subprocess. Si retorna exitosamente, hay GPU. Con GPU: XGBoost usa `device="cuda"`, CatBoost usa `task_type="GPU"`. LightGBM no tiene soporte CUDA en los wheels de pip para Windows — permanece en CPU.

---

# BLOQUE 6 — BACKTESTING (P2)

**P: ¿Por que no basta con el AUC del split 70/30?**

El split 70/30 es una foto estatica. En produccion el modelo corre mes a mes durante anos. El comportamiento de los clientes cambia. El backtesting simula: "¿como hubiera funcionado este modelo si lo hubieras desplegado mes a mes desde septiembre hasta diciembre 2022?"

---

**P: ¿Que es una ventana expandida?**

Con `backtest_train_cutoff = 6`:
- Ola 1: train = p1..p6 → evalua p7
- Ola 2: train = p1..p7 → evalua p8
- Ola 3: train = p1..p8 → evalua p9
- Ola 4: train = p1..p9 → evalua p10

Cada ola tiene mas datos que la anterior. Simula la realidad: en produccion cada mes tienes mas historia disponible.

---

**P: ¿Por que reajustan el preprocesamiento en cada ola?**

Si usaras el scaler ajustado con todos los datos (incluyendo los futuros), estarias usando informacion del futuro para normalizar el pasado — data leakage. En cada ola, el imputador, encoders y scaler se reajustan solo con los datos de entrenamiento de esa ola.

---

**P: ¿Que es el drift_alert_threshold?**

Si en una ola el AUC de entrenamiento es 0.887 y el AUC de evaluacion es 0.836, la caida es 5.1 puntos porcentuales — supera el umbral de 5.0pp y se emite alerta. La alerta es en **puntos porcentuales absolutos**, no en porcentaje relativo.

---

# BLOQUE 7 — SELECCION §7 Y CAMPEON

**P: ¿Por que el campeon de P2 es SVM Lineal y no CatBoost?**

El criterio §7 no es mayor AUC test — es **menor decay promedio en las olas de backtesting**. CatBoost tiene AUC_test = 0.8511 (el mas alto) pero avg_decay_pct = 2.92%. SVM tiene AUC_test = 0.8324 pero avg_decay_pct = 0.67%. Para un sistema de scoring que corre en produccion todos los meses, la estabilidad temporal es mas valiosa que el pico puntual.

---

**P: ¿Por que no gana Naive Bayes si tiene menor avg_decay_pct?**

Naive Bayes tiene avg_decay_pct = 0.62% (menor que SVM con 0.67%) pero avg_auc_backtest = 0.7913 (menor que SVM con 0.8301). El tiebreak es el mayor avg_auc_backtest. SVM es mas estable Y mas preciso.

---

# BLOQUE 8 — ARQUITECTURA Y DISEÑO MLOPS (Clase 1, 2, 3)

**P: ¿Que habria que cambiar para agregar un decimo modelo?**

Solo agregar una entrada en el diccionario que devuelve `construir_modelos()` en `training.py`. El resto del pipeline no se toca. Como dijo el profesor: "¿Que habria que cambiar para agregar un sexto modelo?" — esta es la pregunta exacta de sustentacion.

---

**P: ¿Como escalaria el registro si entrenaran 1000 configuraciones?**

El HPO actual ya optimiza N configuraciones via `RandomizedSearchCV`. Para 1000 variantes bastaria subir `hpo.n_iter` en `config.yaml`. El contrato de salida de `ejecutar_hpo()` no cambia.

---

**P: ¿Que parte del codigo cambiaria al migrar a MLflow?**

Solo `src/registry.py`. Las funciones `guardar_modelo()`, `guardar_metadata()` y `guardar_resumen()` se reemplazarian por `mlflow.start_run()`, `mlflow.log_param()`, `mlflow.log_metric()` y `mlflow.sklearn.log_model()`. `main.py`, `preprocessing.py`, `training.py` y `evaluation.py` no cambiarian.

---

**P: ¿Por que no hay logica de negocio en main.py?**

`main.py` es el orquestador: lee argumentos, carga config, llama a `ejecutar_preprocesamiento()` y `ejecutar_entrenamiento()`. Si la logica estuviera en `main.py`, no podrias reutilizar el pipeline desde un notebook, desde una API o desde un test automatizado sin duplicar codigo.

---

**P: ¿Por que el directorio de salida lleva timestamp?**

Para versionar cada corrida como un experimento independiente. Si corres el pipeline hoy y manana con datos diferentes, cada corrida queda en su propio directorio. Puedes comparar corridas, reproducir cualquiera y auditar cuando se entreno cada modelo. Sin timestamp, cada corrida sobreescribiria la anterior.

---

**P: ¿Que registra el archivo de metadata y para que sirve en produccion?**

Registra: `ml_name`, `performance` (AUC train/test/decay/tiempo), `hyperparameters`, `library_versions`, `timestamp`. En produccion sirve para: auditar cuando se entreno el modelo, reproducir la corrida exacta, comparar versiones, detectar si una libreria cambio de version y puede haber incompatibilidades.

---

# BLOQUE 9 — PREGUNTAS TRAMPA

**P: ¿CuML esta implementado?**

No. RAPIDS/CuML solo esta disponible en Linux. En Windows, la aceleracion GPU se logra via los backends nativos de XGBoost (`device=cuda`) y CatBoost (`task_type=GPU`). Documentado en el README.

---

**P: ¿El backtesting se ejecuta sobre el campeon o sobre todos los modelos?**

Sobre **todos los candidatos que pasan el filtro P1** (8 modelos — KNN queda fuera). Si solo ejecutaras backtesting sobre el campeon preliminar, no podrias comparar la estabilidad temporal entre candidatos para aplicar el criterio §7.

---

**P: ¿Por que el AUC de algunas olas de SVM es mayor que el AUC de entrenamiento?**

En p8: AUC_train_ola = 0.8335, AUC_ola = 0.8347. Decay = -0.14%. Un decay negativo significa que el modelo generaliza mejor en el mes de evaluacion que en el de entrenamiento. Puede ocurrir cuando la distribucion del mes de evaluacion es ligeramente mas "facil" de separar. No es un error — es un resultado valido.

---

**P: ¿Por que el speed-up no es mayor si tienen 24 nucleos?**

Tres razones:
1. Carga desbalanceada: CatBoost tarda 8.06s, KNN tarda 0.07s. El limite es `T_total / max(t_i)`.
2. Overhead de IPC: transferir DataFrames de ~98MB a los workers tiene un costo incluido en T_paralelo.
3. Contencion de GPU: XGBoost y CatBoost comparten la tarjeta durante la fase paralela.

---

**P: ¿Que es el No Free Lunch Theorem?**

No existe un modelo universalmente superior para todos los problemas. Por eso entrenamos 9 modelos de familias distintas y comparamos — cada familia falla de forma diferente. Si uno falla, otro puede capturar el patron.

---

**P: ¿Que es un modelo productivo, reproducible y auditable?**

El profesor lo definio en Clase 2: "Debe ser reproducible, auditable y monitoreable en produccion." Reproducible = semilla fija, versiones exactas en requirements.txt, config.yaml. Auditable = metadata JSON por corrida con timestamp, hiperparametros y versiones de librerias. Monitoreable = backtesting temporal para detectar drift.
