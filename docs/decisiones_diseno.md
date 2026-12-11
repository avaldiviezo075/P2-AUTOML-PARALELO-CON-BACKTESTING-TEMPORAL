# Decisiones de Diseño — Parcial, Práctica 3 y Proyecto Final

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

**Actualización (Proyecto Final):** se agregó una novena tarea, `comparar_challenger`, al final de la
cadena. En el entrenamiento normal no hace nada; en modo challenger aplica la política de aceptación
(D21). La granularidad y la justificación anteriores se mantienen.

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

> **Proyecto Final:** el Registry usa aliases en vez de la etapa `Production`. Ver "Actualizaciones del Proyecto Final".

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

### D8 — Actualización (Proyecto Final, 2026-12-03)

**Cambio:** el decay deja de ser el criterio principal y queda como **filtro**. Entre los candidatos que pasan el filtro gana el de **mayor `avg_auc_backtest`**; la GEC sigue como desempate.

| Paso | Antes (criterio de la P2) | Ahora |
|---|---|---|
| 1. Filtro | decay ≤ 10 % y AUC test ≥ 0.55 | **igual** |
| 2. Drift severo | descalifica al candidato | **igual** |
| 3. Criterio principal | menor `avg_decay_pct` | **mayor `avg_auc_backtest`** |
| 4. Desempate | mayor `avg_auc_backtest`, luego GEC | mayor GEC (métrica de negocio) |
| 5. Todos con drift severo | menor decay promedio (P2 §7) | **igual** |

**Por qué se cambia (Parcial §17: un cambio de decisión se justifica aquí):**
- **Incoherencia detectada en el ciclo de CT.** La política de aceptación del challenger (D21) exige superar al champion en Gini, pero la selección elegía al modelo **más estable**, no al que **mejor ordena**. Resultado: el AutoML entregaba a la comparación justo el candidato con menos opciones de ganar. Además, un decay negativo (un modelo que por azar rinde mejor en el mes fuera de tiempo que en test) ganaba automáticamente.
- **Evidencia (runs de MLflow, experimento `AutoML_VentaFinanciera`):**

  | Ventana | Elegido con el criterio anterior | AUC backtest del elegido | AUC backtest de xgb |
  |---|---|---|---|
  | p1–p5 → p6 (champion v1) | lda | 0.822 | 0.841 |
  | p3–p7 → p8 (v2) | svm_lineal | 0.833 | 0.849 |
  | p4–p8 → p9 (v3) | svm_lineal | 0.820 | 0.847 |
  | p5–p9 → p10 (v4–v6) | naive_bayes (decay −1.32 %) | 0.808 | 0.861 |

**Fuentes:**
- **P2 §7:** el criterio "menor decay promedio" era una exigencia de la P2.
- **Parcial §2 y §8:** *"GetBestModel() se rediseña según la Sección 8"* y *"la lógica de GetBestModel() es una decisión de diseño del grupo (D8)… cómo los combina (filtros, ponderaciones, orden de prioridad u otro esquema). La única condición es que la métrica primaria de negocio forme parte del criterio"*. La GEC sigue en el criterio, y en la aceptación del challenger decide con la regla "negocio no peor" (D21).
- **Código de referencia del profesor** (`pipeline-inferencia-monitoreo-urp-mcd-mlops-2602/src/training.py`): el decay es filtro y gana el mayor AUC (`if r["decay_pct"] < decay_threshold: … r["auc_test"] > champion["auc_test"]`).
- **Clase 13:** la política de aceptación *"puede reutilizar el componente de get_best_model… agregarle una capa de backtesting"*. Por eso se usa el AUC del backtest (mes fuera de tiempo) y no el AUC de test.

**Alcance:** aplica a los entrenamientos posteriores al cambio. El champion v1 (lda) de ese ciclo se reemplazó en el reentrenamiento desde cero del 2026-12-08 (ver la actualización siguiente).

### D8 — Catálogo de modelos (Proyecto Final, 2026-12-08)

**Cambio:** el AutoML pasa de xgb, lgbm, catb, lda, naive bayes gaussiano, MLP, árbol de decisión, KNN ponderado y SVM lineal a **9 modelos de árboles y boosting**: árbol de decisión, random forest, extra trees, AdaBoost, gradient boosting, hist gradient boosting, XGBoost, LightGBM y CatBoost. El criterio de selección (D8 actualizada) no cambia.

**Fuentes:**
- **P1**, grupo "Basados en árboles y ensambles": árbol de decisión, random forest, AdaBoost, gradient boosting y extra trees.
- **P2:** *"XGBoost / LightGBM / CatBoost"*.
- **Feedback del avance:** *"usaste los modelos más clásicos, los más paramétricos… medio basicones… no van a ayudarte en este indicador"*.
- Hist gradient boosting (la versión por histogramas del gradient boosting de sklearn) es **propuesta propia**.

**Resultado** (reentrenamiento desde cero, commit `d25bb6d`): gana **xgb**, que queda como v1 `@champion`. AUC test: xgb 0.8550, lgbm 0.8537, gradient boosting 0.8526, random forest 0.8489, catb 0.8474, hist gradient boosting 0.8471, AdaBoost 0.8419, extra trees 0.8277 y árbol 0.8039. AUC en p6 (backtest) 0.8394, Gini 67.9.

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

## D10 — Referencia del monitoreo y calibración del score (Práctica 3)

> **Proyecto Final:** ya no se recalibra; el O/E solo se mide. Ver "Actualizaciones del Proyecto Final".

**Decisión:** la referencia es la muestra train/test del campeón filtrada a los
meses p1–p6 (181.502 filas). El mes de cada fila se recupera por el índice de la
muestra (`partition` del dato crudo). Se guarda en
`data/output/inference/referencia/` (`referencia_resumen.json` con los cortes y
distribuciones, `referencia.pkl` con el scaler y los encoders).

**Justificación:**
- Coincide con el corte del backtesting (`backtest_train_cutoff: 6`, D9): el mes
  p7 se compara contra lo conocido hasta p6, y el mes anterior de p7 es p6 (§7.3).
- El scaler y los encoders del parcial no se guardaron; se reconstruyen
  re-ejecutando `ejecutar_preprocesamiento(config)` (determinista, semilla 42).
  La reconstrucción se verifica: AUC test 0.8028 y AUC train 0.8041, iguales a los
  del parcial. Si no coincide (tolerancia 0.0001), `preparar_referencia` falla.

**Campeón:** se carga desde el Registry (`naive_bayes_gaussiano`, stage
`Production`) y, si no existe (por ejemplo en una máquina sin `mlflow.db`), desde
el artefacto versionado de la corrida de referencia. La «versión del modelo» de la
trazabilidad es `artefacto:<md5[:12]>` del `.pkl`. No se reentrena nada.

**Calibración (decisión B):** `predict_proba` de GaussianNB está saturado (67 % de
los scores son 0 o 1) y eso deja deciles con empates. Se calibra con Platt
(regresión logística de una variable) sobre el log-odds de
`predict_joint_log_proba`, ajustada con la referencia. El log-odds tiene colas de
hasta −4,4·10⁶; con Platt directo el 99 % de los clientes recibía el mismo score
(0,03289). Por eso el log-odds se transforma con `arcsinh` y se estandariza antes
de ajustar: `p = sigmoide(a·z + b)`, `z = (arcsinh(logodds) − μ)/σ`. La
transformación es monótona: no cambia el orden de los clientes ni el AUC.

**Alternativas descartadas:**
- *Referencia = todo el train/test:* incluye filas de p7–p10 y haría que el PSI de
  esos meses salga artificialmente bajo.
- *Referencia = p6 solo:* un único mes es muy ruidoso para fijar cortes.
- *Sin calibrar:* los empates dejarían menos de 10 bins en el score.
- *Isotónica:* escalonada, vuelve a crear empates.

---

## D11 — Monitoreo integrado en el DAG de inferencia

> **Proyecto Final:** el monitoreo es un DAG propio que la inferencia dispara sin esperar. Ver "Actualizaciones del Proyecto Final".

**Decisión:** un solo DAG, `inferencia_venta_financiera`, con 7 tareas:
`preparar_referencia → cargar_datos → preprocesar_datos → generar_scores →
posprocesar → monitorear → registrar_resultados`. `schedule=None`; el mes entra
por `--conf '{"mes":"p7"}'`.

**Justificación:** los datos que se monitorean (mes crudo, preprocesado, scores)
ya están en memoria en el DAG de inferencia; un DAG aparte tendría que releerlos.
`registrar_resultados` usa `trigger_rule="all_done"`, de modo que si `monitorear`
falla los scores igual se publican y el run de monitoreo queda con
`estado_monitoreo=fallido`. Un fallo del monitoreo nunca bloquea la entrega de
scores. Los reintentos salen de `config.yaml` (bloque `airflow`), igual que en el
DAG del parcial. Por XCom solo viajan rutas e identificadores.

**Alternativa descartada:** DAG de monitoreo separado, disparado al terminar el de
inferencia. Es más modular, pero duplica la lectura de datos y añade un punto de
fallo en el disparo entre DAGs.

**Idempotencia:** `corrida_inf = md5(mes | versión del modelo | data_hash |
git_commit | config_hash)[:16]`. Los archivos se escriben en
`data/output/inference/<mes>/<corrida_inf>/` y los runs de MLflow se buscan por tag
(`corrida_inf`, `etapa`): re-ejecutar un mes reutiliza carpeta y runs.

---

## D12 — Umbrales del semáforo

> **Proyecto Final:** los umbrales vigentes son PSI 0.10 / 0.25 (enunciado 4.3). Ver "Actualizaciones del Proyecto Final".

**Decisión:** PSI y KL: estable < 0,05; moderado 0,05–0,15; alto ≥ 0,15. Una
dimensión se califica por el porcentaje de variables en alerta: ≥ 10 % de
variables en nivel moderado o alto → moderado; ≥ 10 % en nivel alto → alto. El
estado general es el peor de las tres dimensiones.

**Justificación:** son umbrales algo más estrictos que el 0,1/0,25 habitual del
PSI porque el modelo es sensible (GaussianNB, sin regularización) y el costo de
detectar tarde es mayor que el de una falsa alarma en un monitoreo mensual. El KL
usa los mismos valores como punto de partida calibrable. Todos están en
`config.yaml` (`monitoreo_drift`), no en el código.

**Umbrales tecnológicos (propuestos, a calibrar con más historia):** variación de
filas 10 % / 25 %, tiempo total de tareas 600 s / 1800 s, CPU 80 % / 95 %, RAM
80 % / 90 %; una fecha de datos distinta de la esperada es alto.

**Plan de acción por nivel** (también en `config.yaml`): estable → continuar;
moderado → revisar variables en alerta y vigilar el mes siguiente; alto →
escalar al responsable del modelo, verificar primero la calidad de los datos de
origen (carga incompleta, cambio de formato) y decidir si se usa el score del
mes. En esta práctica ninguna alerta reentrena el modelo: las políticas de
reentrenamiento se definen en la S13.

---

## D13 — Construcción de los histogramas de referencia

**Decisión:** 10 bins por deciles de la referencia (cortes deduplicados, intervalos
cerrados a la derecha). Los nulos no entran al histograma: se miden aparte como
porcentaje del dato crudo y se reportan junto al PSI. Las categóricas (2 de 61
variables) se comparan por frecuencia de categoría, con «Otros» para categorías
no vistas en la referencia. Epsilon 1e-6 para evitar log(0).

**Justificación:**
- Los deciles dan el mismo peso a cada tramo de la referencia y no dependen de la
  escala. 14 de las 61 variables tienen 3 bins o menos y 1 es constante; esto es
  esperable en variables de conteo y se reporta como `n_bins`.
- Las variables se monitorean tal como entran al modelo (preprocesadas) y los
  nulos se miden en el dato crudo, que es donde se originan.
- **Valores imputados:** el preprocesamiento del parcial imputa los nulos antes
  del modelo (0 en las numéricas y la categoría «Otros» en las categóricas). El PSI/KL se calcula sobre la variable ya imputada (es lo que el
  modelo recibe), por lo que un aumento de nulos desplaza el histograma hacia el
  valor de imputación y se detecta ahí. Además, el porcentaje de nulos del dato
  crudo se reporta por variable (`pct_nulos` frente a `pct_nulos_referencia`),
  para distinguir un cambio de distribución real de un aumento de datos
  faltantes. Los nulos nunca entran como un bin del histograma.
- Para los grupos de ejecución no sirve comparar los `qcut` de cada mes: por
  construcción dan los mismos porcentajes todos los meses (5 %, 9 %, …). Por eso
  el monitoreo asigna los grupos con los **cortes de puntuación fijos de la
  referencia** y compara esa distribución; el grupo oficial de la campaña (`qcut`
  mensual) se guarda aparte en el reporte.

**Alternativa descartada:** bins de igual ancho: con colas largas casi todo cae en
un solo bin.

---

## D14 — Periodicidad de la inferencia y el monitoreo

**Decisión:** mensual, sobre la partición nueva, alineada con D9 (`0 1 1 * *` en
producción). En la entrega `schedule=None` y el mes se pasa por `--conf`.

**Justificación:** los datos llegan por particiones mensuales y el semáforo
compara mes contra referencia y mes anterior. Ejecutar con mayor frecuencia
compararía particiones incompletas.

---

## Nota — variables de negocio del posprocesamiento

El Word (§5) indica que `monto` y `grp_campecs06m` no entran al modelo, pero el
campeón del parcial sí las usa como features. Se mantiene el campeón tal como
está (sin reentrenar) y el posprocesamiento las lee del dato crudo solo para
calcular `puntuacion_tlv`. Se documenta la diferencia en lugar de modificar el
modelo.

**Proyecto Final (2026-12-08):** como el modelo se reentrenó desde cero, se aplica la regla de la P3
§5 tal cual: *"Las variables monto, prob_value_contact y grp_campecs06m son variables de negocio: no
entran al modelo, solo al posprocesamiento."* `monto` y `grp_campecs06m` pasan a `columnas_id` en
`config.yaml` (`prob_value_contact` ya estaba fuera). El modelo usa 59 variables y el
posprocesamiento sigue leyendo las tres del mes crudo.

---

## Actualizaciones del Proyecto Final a decisiones anteriores

El enunciado del Proyecto Final pide continuar el mismo repositorio y documentar todo cambio. Estas
decisiones de la P2 y de la P3 cambiaron. El texto original se conserva arriba para que quede la
trazabilidad; lo vigente es lo de esta sección.

| Decisión | Antes | Ahora (Proyecto Final) | Por qué / fuente |
|---|---|---|---|
| Esquema temporal | El backtesting evaluaba meses que el modelo ya había visto | Entrena con **p1–p5**, **p6** es la referencia fuera de tiempo (backtest) y **p7 en adelante** es producción | Evita la fuga de información. Mismo esquema que el repo del profesor (`reference_period: 6`, D10 de su configuración) |
| D6 — Registry | Etapa `Production` del Model Registry | **Aliases** `@champion`, `@challenger` y `@champion_anterior` (este último es para revertir) | Enunciado 4.1: "Model Registry (alias champion y challenger)". `register_champion` del profesor usa `set_registered_model_alias` |
| D8 — GetBestModel | Menor `avg_decay_pct` | Decay como filtro (≤ 10 %) y gana el mayor `avg_auc_backtest`; desempate por GEC | Ver "D8 — Actualización" arriba |
| D8 — Catálogo | Lineales, probabilísticos y boosting | 9 modelos de árboles y boosting | Ver "D8 — Catálogo de modelos" arriba |
| D10 — Calibración | Platt sobre log-odds (el champion era GaussianNB, saturado) | **Sin recalibración:** la probabilidad es `predict_proba` del champion y la calibración solo se **mide** con O/E (monitoreo y aceptación del challenger) | El enunciado 4.3 pide medir la calibración (O/E), no recalibrar. Feedback del avance: *"Yo no te pedí que calibraras"*. Medición con xgb: O/E en p6 1.01 sin recalibrar. Platt era para GaussianNB, que ya no está en el catálogo |
| Variables de negocio | `monto` y `grp_campecs06m` entraban al modelo | Fuera del modelo, solo en el posprocesamiento | P3 §5; ver la nota de variables de negocio arriba |
| D11 — Monitoreo | Integrado en el DAG de inferencia | **DAG propio** `monitoreo_venta_financiera`, que la inferencia dispara sin esperar (`TriggerDagRunOperator`, `wait_for_completion=False`). Etapas en paralelo y una consolidación | Patrón del repo del profesor (clase 11: el pipeline de inferencia "dispara, sin esperarlo, al pipeline de monitoreo"). La alternativa que la P3 había descartado es la que pide el curso |
| D12 — Umbrales | PSI/KL: 0.05 / 0.15 | **0.10 / 0.25** (ámbar / rojo) y el resto de umbrales del enunciado 4.3 | Enunciado 4.3 y tablero S13. El motivo de la P3 (GaussianNB "sensible") ya no aplica |

---

## D20 — Política de gatillo del challenger

**Decisión** (`config.yaml` → `monitoreo.gatillo`): se entrena un challenger cuando se cumple
alguna de estas reglas.

1. **Confirmación:** el diagnóstico cruzado del monitoreo da *concept drift* (`sin_drift__cae`) o
   *data drift y concept drift* (`con_drift__cae`) en **2 meses medidos seguidos**.
2. **Caída inmediata:** el Gini del mes medido cae **≥ 5 puntos** frente al backtest, sin esperar
   confirmación.
3. **Bloqueo:** si ya hay un challenger pendiente, no se dispara otro. Hay un solo `@challenger` a la vez.

**Por qué esa combinación:**

- El enunciado 4.3 define que el *concept drift* (o data + concept drift) es gatillo de challenger.
  El *data drift* solo (covariate shift) **no** reentrena: "vigilar; no reentrenar solo por esto".
  Así se evita reentrenar por movimientos de la población que no cambian la relación entre las
  variables y el target.
- **Dos meses** porque el enunciado habla de una "combinación de señales que **confirma** un concept
  drift". Un solo mes puede ser ruido: p8 tuvo O/E 1.47 (el modelo subestimó la venta) y p9 volvió a 1.05.
- **5 puntos** es el umbral rojo de la caída de Gini del 4.3. Una caída así es grave y no se espera
  un segundo mes.
- **Uno a la vez**, para que cada decisión de reemplazo tenga un solo candidato y una sola comparación trazable.
- El gatillo de un champion **solo cuenta los meses que puntuó ese champion**. Los meses de un
  modelo anterior no confirman nada del nuevo.

**Evidencia (datos reales, sin forzar):** con xgb v1 (2026-12-08), el diagnóstico de los meses
medidos p7–p11 fue *concept drift* solo en p8 (O/E 1.47, sin data drift en el score). Los demás meses
dieron "todo en orden". La regla 1 no se cumplió, porque no hubo dos meses seguidos. La regla 2
tampoco: la peor caída de Gini frente al backtest fue de 1.2 puntos, en p7, y desde p8 el Gini
estuvo por encima del backtest. La regla 3 está cubierta por pruebas automáticas
(`tests/test_monitoreo.py`). Como los datos no dispararon el gatillo, se forzó de forma declarada
(enunciado 4.1; ver D21 y `docs/cd_ct.md`). Todo queda en `data/monitoring/<mes>/gatillo_<mes>.json`
y en los tags `gatillo_*` del run de monitoreo en MLflow.

**Alternativas descartadas:** gatillo por tiempo fijo, que reentrena aunque el modelo esté sano;
y gatillo por data drift, que según el 4.3 no es motivo suficiente.

---

## D21 — Estrategia de reemplazo y política de aceptación del challenger

**Ventana de datos:** el challenger usa las **mismas variables con meses más recientes**. Es el
primer "sabor" de reentrenamiento de la clase 13. Repite el esquema del champion (5 meses de
entrenamiento + 1 de referencia) corrido en el tiempo. Si el gatillo mide el mes `pC`, el
challenger entrena con `p(C-6)..p(C-2)` y hace backtest en `p(C-1)`. **Ambos modelos se
comparan en `pC`**, un mes que ninguno de los dos vio. Se usa el
mismo AutoML (HPO con Optuna, 9 algoritmos, GetBestModel D8).

**Política de aceptación** (`config.yaml` → `monitoreo.challenger.aceptacion`). El challenger gana
solo si cumple **todo**:

| Criterio | Regla | Por qué |
|---|---|---|
| Performance | Gini challenger ≥ Gini champion **+ 1 punto** | Un margen evita reemplazar por diferencias que son ruido |
| Calibración | O/E global del challenger en **[0.9, 1.1]** (verde del 4.3) | La ganancia esperada usa la probabilidad: un modelo descalibrado decide mal aunque ordene bien |
| Negocio | Ganancia real del 20 % superior **no peor** que la del champion | El enunciado 4.1 pide la comparación "en la métrica de negocio" |

**Si pierde:** se quita el alias `@challenger`, el champion sigue y se libera el gatillo. La
versión queda en el Registry con `decision = rechazado_por_politica`.

**Si gana:** con `modo_aprobacion: manual`, queda `@challenger` esperando a la persona
responsable (ver `docs/cd_ct.md`). El reemplazo es una **política**: el humano da el doble check
sobre un challenger que ya la superó, pero no puede aprobar uno que perdió (PDF S14: "solo lo
reemplaza si la supera"; clase 13: "igual alguien tiene que dar el doble check manual").

**Evidencia** (`data/monitoring/challenger/comparacion_v*.json`, runs `etapa=comparacion_challenger`).
Los datos no dispararon el gatillo (D20), así que se forzó de forma declarada (enunciado 4.1):

| Challenger | Entrena / ref. | Compara en | Gini champion → challenger | O/E | Ganancia top 20 % champion → challenger | Resultado |
|---|---|---|---|---|---|---|
| v2 xgb (forzado: p8 fue el único mes con concept drift) | p2–p6 / p7 | p8 | 69.17 → 69.05 ✗ | 1.47 ✗ | 1 374 250 → 1 375 750 ✓ | pierde |
| v3 xgb (forzado: último mes con target) | p5–p9 / p10 | p11 | 71.90 → 72.32 (+0.42 < 1) ✗ | 0.83 ✗ | 19 550 → 22 050 ✓ | pierde |
| v4 xgb (demostración: margen 0 y O/E sin evaluar) | p5–p9 / p10 | p11 | 71.90 → 72.32 ✓ | no se evalúa | 19 550 → 22 050 ✓ | gana → aprobado y revertido |

Con la política real, el challenger no supera al champion por más de 1 punto de Gini ni corrige el
O/E: en p8 el O/E de los dos modelos es 1.47, lo que apunta al mes y no al modelo. v4 es el mismo
modelo que v3; solo cambió la política, de forma declarada y solo en `config.yaml`, para demostrar
la aprobación y la reversión. Después se restauró (ver `docs/cd_ct.md`).

**Convivencia o modo sombra:** no se implementa. El enunciado 4.1 lo menciona como opción, no como
requisito. La comparación de los dos modelos en el mismo mes fuera de tiempo cumple un papel parecido,
pero no es un modo sombra: el challenger no puntúa en paralelo los meses de producción.

---

## D22 — Detección del concept drift con un target que llega con rezago

**Decisión:** el target del modelo 1 llega **1 mes después** (`monitoreo.rezago_target_meses: 1`;
propuesta propia, aprobada el 2026-12-03: el resultado de la campaña de un mes se conoce al
siguiente). Al monitorear `pM`:

- **Nivel 1 (alerta temprana, sin target) de `pM`:** PSI de las variables (crudas y
  preprocesadas), PSI ponderado por la importancia de cada variable, PSI y KL del score, migración
  entre buckets frente al mes anterior, grupos de ejecución y operativo (volumen, duración frente a
  su mediana, duplicados en la entrada y reintentos del DAG, como el tablero S13). El día de
  llegada de los datos (SLA día 3 del tablero S13) no se mide: el dataset del curso no trae la
  fecha de llegada de cada archivo.
- **Nivel 2 (directo, con target) de `p(M-1)`:** Gini frente al backtest, O/E global y por decil,
  relación variable-target en las 5 variables más importantes (tasa de venta por tramo frente a p6),
  orden de los grupos de ejecución, leads gestionados y vendidos por grupo, y valor de negocio
  (intentos, éxitos y valor incremental del 20 % superior frente a la tasa de venta del mes).

**Cómo se confirma el concept drift:** el **diagnóstico cruzado** del enunciado 4.3 combina el
drift del mes medido (PSI del score o ponderado en ámbar o rojo) con su performance real (caída de
Gini u O/E en rojo):

| Drift | Performance | Diagnóstico | Acción |
|---|---|---|---|
| No | Estable | Todo en orden | El champion se mantiene |
| Sí | Estable | Data drift benigno | Vigilar; no reentrenar solo por esto |
| No | Cae | **Concept drift** | Gatillo de challenger (D20) |
| Sí | Cae | Data y concept drift | Gatillo y revisión de variables |

La relación variable-target es la señal más directa de que cambió `P(y|X)`. En p11,
`ctd_camptot06m` tuvo una diferencia relativa de 40.7 % en un tramo relevante (rojo).

**Mientras el target no llega**, el nivel 1 alerta antes. El PSI ponderado subió todos los meses,
de 0.003 en p7 a 0.107 en p12 (ámbar), cuando el target de p12 todavía no llega.

**Medir con el modelo correcto:** el nivel 2 usa la referencia **del modelo que puntuó el mes
medido**. Si en el medio hubo un cambio de champion, se mide al modelo que realmente decidió la
campaña de ese mes.

---

## D23 — Qué prueba el CI, qué no puede probar y limitaciones de GitHub

**Qué prueba** (`.github/workflows/ci.yml`, como el `ci.yml` del profesor), en cada push o pull
request a `main`:

1. **`pruebas`:** pytest con dependencias livianas (`requirements-ci.txt`), 37 pruebas:
   - configuración coherente (umbrales en orden, políticas declaradas, nombre no publicado);
   - PSI, semáforo y los 4 casos del diagnóstico cruzado;
   - las 3 reglas del gatillo;
   - GetBestModel D8;
   - aprobar, rechazar, revertir y reaprobar con un **Model Registry simulado**;
   - leads por grupo, valor incremental, duplicados y reintentos del tablero S13;
   - que el tablero se genere solo con agregados.
2. **`imagen`:** construye la imagen Docker del proyecto y verifica que los 4 DAG cargan sin errores.
3. **`publicar`:** solo en `main`, publica el tablero (`reports/`) en GitHub Pages.

**Qué no puede probar:** entrenar, puntuar ni monitorear con los datos reales, ni ejecutar
Airflow o MLflow. El runner de GitHub no tiene los datos, ni GPU, ni acceso al Airflow y al MLflow
del proyecto (enunciado 4.4, clase 13). Por eso el CD/CT corre en la plataforma local, y GitHub
queda como repositorio, CI y publicación del tablero.

**Otras limitaciones de usar GitHub y cómo se mitigan** (pregunta de la sección 4.4):

| Limitación | En este proyecto | Mitigación |
|---|---|---|
| **Datos** | Los datos de clientes no pueden subirse a un repositorio público | `data/input/` en `.gitignore`; los datos se descargan del Drive del curso (`src/drive.py`). El tablero publica solo agregados y el CI usa datos sintéticos |
| **Seguridad** | En un repo público, un runner autohospedado permite que un pull request de un fork ejecute código en la máquina del grupo | No se usa runner autohospedado de GitHub (el enunciado exige repo privado para eso). El CI/CD/CT local usa Jenkins, que solo lee `main` cada minuto: nadie de afuera puede dispararlo (propuesta propia; clase 14: Jenkins también sirve; ver `docs/ci_cd_ct_local.md`). No hay secretos en el repo (`.env` ignorado) |
| **Almacenamiento** | Límites de tamaño por archivo y por repositorio; no sirve para modelos ni artefactos | `*.pkl` y `mlflow/artifacts/` fuera del repo. Los modelos viven en MLflow local |
| **Costos y cuotas** | Gratis para repos públicos, con límites por job (6 h) y runners de 16 GB sin GPU | El CI es liviano (pytest + build) y el entrenamiento nunca corre en el runner |
| **Dependencia del proveedor** | El workflow y Pages son de GitHub | Los pasos del CI son comandos estándar (`pytest`, `docker build`) que se corren igual en local o en otra herramienta de CI. El pipeline completo corre con `docker compose` sin GitHub |

---

## D24 — Qué decisión de negocio habilita el tablero y cuál es la siguiente mejora

**Decisión que habilita:** cada mes, la persona responsable responde con el tablero (`reports/`,
publicado en GitHub Pages) a **"¿podemos usar el score de este mes para la campaña de préstamos,
y qué hacemos si no?"**.

- **Usar o no el score del mes.** Las alertas operativas y de datos se ven antes de usarlo. En p11
  llegaron **76 044 clientes, −76 % frente a p10** (operativo en rojo), y la acción del runbook es
  validar la carga antes de usar los scores.
- **Mantener, vigilar o reemplazar el modelo.** El diagnóstico cruzado y el gatillo dicen si hay
  concept drift. La pestaña Champion/Challenger muestra la comparación y el botón para que la
  persona responsable apruebe, rechace o revierta.
- **Cuánto vale el modelo.** El valor incremental frente a contactar al azar justifica la
  existencia del modelo: con v1 fue positivo todos los meses medidos.

Cada indicador del tablero lleva su pregunta, su umbral y su acción, y la pestaña Analítica cruza
indicadores para llegar al problema de fondo (enunciado 4.5).

**Siguiente mejora de la cartera:** completar la cartera con los modelos 2 (monto de adquisición) y
3 (cancelación en los primeros 3 meses) del enunciado, que en este proyecto quedaron fuera por ser un
grupo de 1 integrante. En el modelo 1, la señal más repetida fue la calibración: el O/E de v1 salió
del verde en p8, p10 y p11 aunque el Gini se mantuvo entre 66.7 y 71.9. Esa señal se vigila con el
diagnóstico cruzado y, si se confirma, dispara un challenger (D20); no se recalibra fuera del
modelo.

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
| D10 — Referencia y calibración (P3) | `src/inference.py`, `config/config.yaml` |
| D11 — DAG de inferencia (P3) | `dags/inference_dag.py`, `src/inference.py`, `src/posprocessing.py`, `docker-compose.p3.yml` |
| D12 — Umbrales (P3) | `config/config.yaml`, `src/drift.py` |
| D13 — Histogramas (P3) | `src/drift.py`, `src/inference.py` |
| D14 — Periodicidad (P3) | `config/config.yaml`, `dags/inference_dag.py` |
| D20 — Gatillo | `config/config.yaml`, `src/monitoreo.py`, `dags/monitoring_dag.py` |
| D21 — Reemplazo y aceptación | `config/config.yaml`, `src/challenger.py`, `dags/automl_dag.py`, `src/registry.py` |
| D22 — Concept drift con rezago | `config/config.yaml`, `src/monitoreo.py`, `dags/monitoring_dag.py` |
| D23 — CI | `.github/workflows/ci.yml`, `tests/`, `requirements-ci.txt` |
| D24 — Tablero | `src/tablero.py`, `reports/`, `dags/monitoring_dag.py`, `dags/approval_dag.py` |
