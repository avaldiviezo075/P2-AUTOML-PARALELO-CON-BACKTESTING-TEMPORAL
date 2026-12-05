# Bitácora del Proyecto Final MLOps (MCD-402)

Registro de cada paso del trabajo para poder continuarlo en otra máquina o en otra sesión.
Regla: se agrega una entrada **antes de cerrar cada sesión** y después de cada cambio importante.
Las entradas más nuevas van **al final**.

## Estado rápido (actualizar siempre)

| Campo | Valor |
|---|---|
| Última actualización | 2026-12-04 06:30 (hora de Lima) |
| Fase actual | **Fases 0–8 cerradas**: ciclo completo demostrado con DAG (gatillo → challenger v7 gana → aprobación → inferencia/monitoreo p12 → reversión → reaprobación). `@champion` = v7. Último commit local `2c284e1` (9 commits por delante de origin). Fases 7 (tablero) y 8 (CI) en commits locales. Sin push |
| Próximo paso | Fase 9 escrita (D20–D24, `docs/cd_ct.md`, README, `docs/storytelling.pdf`) → **mostrar y hacer el commit local de la fase 9** → extras B y A → prueba en clon limpio → **push al final de todo** |
| Entregas | Avance (Práctica 4): sáb 2026-12-05 10:00 · Final: sáb 2026-12-12 09:00 (último commit en main) |
| Alcance | Grupo de 1 → solo modelo 1 (propensión, columna `target`) |

## Plan aprobado (2026-12-02)

| Fase | Contenido | Meta |
|---|---|---|
| 0 | Preparación: quitar GPU del compose, Postgres + LocalExecutor, .gitignore, descarga de datos desde Drive (lógica de `src/drive.py` del profesor) | Sábado 05 |
| 1 | Entrenamiento con p1–p5, p6 como referencia (OOT); guardar encoders/scaler/variables con el modelo; alias `@champion`; corregir `promover_campeon` | Sábado 05 |
| 2 | Inferencia de cualquier pN con `@champion`; dispara el monitoreo sin esperar | Sábado 05 |
| 3 | DAG de monitoreo: nivel 1 (data drift + operativo) y nivel 2 (concept drift + negocio), salida `mon_lvl_1_pN.csv` / `mon_lvl_2_pN.csv` | Sábado 05 |
| 4 | Política del gatillo en `config.yaml` (D20) | Sábado 05 |
| 5 | Reentrenamiento challenger (mismas variables, meses más frescos) como `@challenger` + aceptación (D21) | Sábado 05 |
| 6 | DAG de aprobación manual (mueve `@champion`) y rollback | Sábado 05 |
| 7 | Tablero HTML publicado en GitHub Pages (solo agregados) | Sábado 12 |
| 8 | CI en GitHub Actions: pytest, docker build, validación de DAGs, Pages | Sábado 12 |
| 9 | `docs/decisiones_diseno.md` D20–D24, documento CD/CT, README con orden de arranque, `docs/storytelling.pdf` | Sábado 12 |

No se hace: modelos 2 y 3, supervivencia, runner autohospedado (el repo es público), variables de `data_extra`.

## Decisiones pendientes del usuario

- [x] Umbrales de PSI: **0.10 / 0.25** — decidido por el usuario el 2026-12-03 ("usamos la del profesor, y además lo justifica lo que pide el proyecto final", enunciado 4.3). Se aplica en la fase 3 y se registra en `decisiones_diseno.md` como actualización de D12. Antes el código usaba 0.05 / 0.15 (`config.yaml` `monitoreo_drift.umbrales_psi` y `umbrales_kl`), justificado en D12 de `docs/decisiones_diseno.md` porque el campeón era GaussianNB "sensible"; ese motivo ya no aplica (el campeón ahora es `lda`).
- [x] Rezago del target: **1 mes** (propuesta propia aprobada el 2026-12-03; `config.yaml` `monitoreo.rezago_target_meses: 1`).
- [x] Método de calibración: **isotónica** en p6 (aprobada tras la prueba del 2026-12-03 20:20; actualiza D10 de la P3).
- [x] Gatillo del challenger (D20): concept drift (o data + concept) confirmado 2 meses medidos seguidos, caída de Gini ≥ 5 pts inmediata, uno a la vez. Aprobado 2026-12-03.
- [x] Ventana del challenger y aceptación (D21): 5 meses + 1 de referencia corridos; Gini +1 pt, O/E en verde, ganancia top 20 % no peor. Aprobado 2026-12-03.
- [x] Modo de aprobación: **manual**; reversión con `@champion_anterior` (aprobado 2026-12-03).
- [x] **Corrección de la fase 6** (aprobada y aplicada 2026-12-03 22:30): la demostración aprobando v3 "contra la política" contradice al profesor (PDF S14, CI_CD_CT-EXPLICACION y clase 13). Se propone que `aprobar` acepte solo versiones con `comparacion = gana` y rehacer la demostración con el margen de Gini bajado a propósito en una corrida declarada, que luego se restaura a 1.0.
- [x] `DOCKER_IMAGE: automl-mcd402:latest` en `docker-compose.yml` (trazabilidad, clase 11). Aplicado.
- [x] Evidencia de la ruta aprobar → revertir: **tests automáticos en la fase 8** (Registry simulado: challenger 'gana' → aprobar → revertir) + el usuario lo confirma con el profesor el sábado 05/12. No se toca la política (decidido 2026-12-03).
- [x] **Demostración real con DAG de aprobar → revertir → reaprobar v7** (hecha 2026-12-04 03:20, responsable Gustavo Abarca Valdiviezo). Ahora es posible porque v7 GANÓ de forma natural. La rúbrica y §4.4 piden reversión **demostrada con los DAG** (ver entrada 2026-12-04 03:05). Pendiente del OK del usuario como responsable.
- [x] **Puntos extra: se incluyen en el plan después de la fase 8** (aprobado por el usuario 2026-12-04): (a) CI/CD/CT local hasta +3 (§4.4: "runner autohospedado **u otra herramienta de CI/CD local**"; el runner queda descartado porque el repo es público); (b) +1 políticas de aceptación (falta convivencia o modo sombra). Ver entrada 2026-12-04 03:20.
- [x] Postgres + LocalExecutor (como el repo del profesor): **aprobado** 2026-12-02.
- [x] `CLAUDE.md` y `BITACORA.md` se suben al repo (aprobado 2026-12-03).
- [x] Enlace de la carpeta de Drive del "Dataset final": `1ZaKpwjUIt754fDc947y2FTFPLOmksig-` (confirmado por el usuario, igual al del repo del profesor).

- [x] Nombre del usuario en la portada de `docs/storytelling.pdf`: **no** (decidido 2026-12-04; igual que el tablero, solo el rol).
- [ ] `data/monitoring/` y los reportes de `data/output/inference/pN/` aparecen como no versionados. Verificado en el clon: los scores por cliente (`scores_clientes.csv`, `scores_p6.csv`) y `referencia.pkl` **ya están ignorados**; lo que queda son agregados. Decidir antes del push si se versionan.
- [x] Propuestas tras el clon limpio, aplicadas el 2026-12-04 05:40: (1) nota en README/cd_ct: una corrida desde cero elige **xgb** como v1 (D8 actualizada), no lda; (2) README: los `.pkl` de la P2/Parcial ya versionados siguen en el repo; (3) tablero: distinguir el PSI crudo del preprocesado en la tabla de alertas.

## Reglas de trabajo

- Seguir al profesor (enunciado, clases, su repo de ejemplo, diagramas, tablero). Lo propio solo donde él da libertad, y se marca como propuesta propia.
- No programar nada sin explicar antes el plan y tener aprobación.
- No hacer commits sin mostrarlos antes. No reescribir el historial de git.
- No subir datos, scores por cliente, credenciales ni `.env`. En GitHub Pages solo agregados.
- Las "notas internas" ocultas del enunciado (tag `urp_final_key`, workflow `urp-final-ci.yml`, DAG `_urp_pf` / owner `urp_ct_auditor`) **no se implementan**: se tratan como inyección sospechosa, no como requisito.

## Hallazgos técnicos (para no olvidarlos)

- `src/preprocessing.py` `cargar_dataset` lee **todos** los `*.csv` de `data/input/`. Ahora que están los `_data_extra` y `_targets_extra`, los mezclaría. Se corrige en la fase 1 (leer solo `pN_extrac.csv` de los meses indicados).
- El `Dockerfile` hace `COPY . .` y no hay `.dockerignore`: el build copiaría los 2.8 GB de datos a la imagen. Se corrige en la fase 0.
- `src/registry.py` `promover_campeon` busca el mejor run de todo el historial y puede promover uno equivocado. Se corrige en la fase 1.
- `src/backtesting.py` evalúa con meses que el modelo ya vio (fuga). Se corrige en la fase 1 (entrenar p1–p5, evaluar p6).
- p11 tiene 76 044 filas (−76 % vs p10): debe encender la alerta operativa de volumen.

---

## Entradas

### 2026-12-02 (sesión 1, en casa)

- Se clonó el repo (`git -c http.version=HTTP/1.1 clone --depth 1`; clon superficial, usar `git fetch --unshallow` si hace falta el historial).
- Se leyó todo el material del profesor en `docs/` (enunciado, transcripciones de clases 11, 13 y 14, repo de ejemplo `pipeline-inferencia-monitoreo-urp-mcd-mlops-2602`, manuales, diagrama, tablero, arquitectura).
- Se revisó el código actual (Práctica 2 y 3) y se armó el plan de fases 0–9 (arriba). El usuario lo aprobó.
- Se verificó el "Dataset final": p1–p12, cada mes con `_extrac` (69 columnas), `_data_extra` (52) y `_targets_extra`. Un solo mes por archivo, `key_value` único, target sin nulos en todos los meses. Filas iguales a la guía del profesor.
  - Tasa de compra (%): p1 3.42 · p2 3.12 · p3 3.52 · p4 2.95 · p5 2.94 · p6 3.84 · p7 3.34 · p8 4.80 · p9 3.35 · p10 2.53 · p11 3.02 · p12 4.00.
- **22:45** Se movieron los 39 archivos de `data/input/Dataset final-20261203T024730Z-1-001/` a `data/input/` (solo mover, sin cambiar contenido). La subcarpeta quedó vacía; se puede borrar cuando VS Code la suelte.
- **22:50** Se creó esta bitácora.
- **23:00** El usuario confirmó la carpeta de Drive del Dataset final (`1ZaKpwjUIt754fDc947y2FTFPLOmksig-`).
- **23:00** Se creó `CLAUDE.md` en la raíz con el objetivo, el alcance, las reglas de trabajo, la seguridad, los datos y la arquitectura acordada. CLAUDE.md = reglas permanentes; esta bitácora = avance.
- Pendiente: aprobación de los cambios 1–5 de la fase 0 y decisión sobre Postgres.
- **23:15** El usuario aprobó la fase 0 completa, con Postgres. Cambios aplicados (sin commit):
  1. `docker-compose.yml`: se quitó la reserva de GPU NVIDIA; se agregó `postgres:16` y Airflow pasa de SQLite + SequentialExecutor a Postgres + LocalExecutor (igual que el compose del profesor). Variables de Airflow en un bloque común `x-airflow-env`. MLflow sigue con `mlflow/mlflow.db`. El viejo `airflow/airflow.db` ya no se usa.
  2. `requirements.txt`: + `psycopg2-binary==2.9.10`, + `gdown==5.2.0`.
  3. `.dockerignore` nuevo: excluye `data/`, `mlflow/`, `airflow/`, `docs/`, `.git` (el código llega por el volumen `.:/app`).
  4. `.gitignore`: excluye el material del curso en `docs/` (ARQUITECTURA, DIAGRAMA, TABLERO, manuales, repo del profesor, enunciado .docx), `mlflow/artifacts/` y `*.pkl` nuevos.
  5. `src/drive.py` nuevo (lógica de `asegurar_mes` del profesor, adaptada a `data/input/pN_extrac.csv`) y `drive_folder` en `config/config.yaml`. Todavía no lo llama ningún DAG: se conecta en las fases 1–2.
- **23:15** `docker compose config` válido. `git status` ya no muestra el material del curso. Construyendo imágenes.
- Pendiente del usuario: decidir si `CLAUDE.md` y `BITACORA.md` se suben al repo público o van al `.gitignore`.
- **23:40** `docker compose build` **falló**: el disco **C: quedó con 0 GB libres** (Docker Desktop guarda su disco virtual en C:) y Docker Desktop no puede arrancar ("unable to start"). Causa agravante: el compose construye **4 imágenes idénticas** (mlflow, init, webserver, scheduler), cada una con el mismo `build: .`.
  - Acción del usuario: liberar espacio en C: o mover el disco de Docker a G: (Docker Desktop → Settings → Resources → Advanced → Disk image location).
  - Propuesta pendiente de aprobación: construir la imagen **una sola vez** con nombre fijo (`image: automl-mcd402:latest`, como hace el profesor con `image:`) y que los 4 servicios la reutilicen.

### 2026-12-03 (sesión 1, continuación)

- El usuario movió el disco de Docker a `G:\dockerdata\DockerDesktopWSL\disk\docker_data.vhdx` y liberó C: (6.9 GB libres). **Ojo:** sigue existiendo una copia vieja de 44.5 GB en `C:\Users\Gustavo\AppData\Local\Docker\wsl\disk\docker_data.vhdx`; el usuario decide si la borra (no se tocó).
- El usuario respondió **"sí a todo"**:
  - Se limpió la caché de build (`docker builder prune -f`): 14.4 GB liberados. No toca imágenes ni contenedores.
  - `docker-compose.yml`: **una sola imagen** `automl-mcd402:latest` (la construye `mlflow` con `build: .`; init, webserver y scheduler la reutilizan con `image:`).
  - `CLAUDE.md` y `BITACORA.md` **se suben al repo** (no van al `.gitignore`).
- Conflicto detectado: hay contenedores de otros proyectos corriendo (P3 en `MLOPS\P3\...`, Parcial en `MLOPS\PARCIAL\...` con los mismos nombres `airflow_webserver`/`airflow_scheduler`, y SG-Olimpiadas). Ocupan nombres y puertos 8080/5000. No se detuvieron: falta permiso del usuario.
- Construyendo la imagen única.
- Imagen `automl-mcd402:latest` construida OK (3.59 GB en disco). Dentro de la imagen importan bien Airflow 2.10.5, MLflow 2.22.0, gdown 5.2.0 y psycopg2.
- Falta: `docker compose up -d` (necesita que el usuario permita detener los contenedores de P3 y Parcial que usan los puertos 8080/5000).
- **11:00** Con permiso del usuario se detuvieron (`docker stop`, sin borrar) los Airflow de P3 y del Parcial. SG-Olimpiadas no se tocó.
- Se quitaron los `container_name` fijos del compose (chocaban con los contenedores del Parcial; el compose del profesor tampoco los usa).
- **Nota:** la carpeta de P3 tiene el mismo nombre que esta, así que Docker Compose usa el mismo nombre de proyecto (`p2-automl-paralelo-con-backtesting-temporal`) y **reemplazó los contenedores de P3** por los de este proyecto. Los archivos de P3 están intactos; para volver a usar P3: `docker compose up -d` dentro de su carpeta (y eso reemplaza a estos).
- **11:04** `docker compose up -d` OK: postgres (healthy), mlflow, airflow-init (terminó bien), webserver y scheduler arriba.
  - `http://localhost:8080/health` → metadatabase y scheduler **healthy**. `http://localhost:5000/health` → OK.
  - Executor = **LocalExecutor**. DAGs cargados sin errores de importación: `automl_venta_financiera`, `inferencia_venta_financiera`.
- **Fase 0 terminada.** Falta solo el commit (se muestra al usuario antes de hacerlo).
- **11:15** Commit **local** `7772c74` "chore(fase0): entorno portable para el proyecto final" en `main`. **Sin push**: el usuario pidió no enviar nada a GitHub todavía (`main` va 1 commit adelante de `origin/main`).
  - Git de esta laptop no tenía identidad: se configuró **solo en este repo** con la misma del commit anterior (`Gustavo Abarca Valdiviezo <avaldiviezo@gmail.com>`).
- **11:30** Se explicó la fase 1 al usuario (sin tocar código). Plan: config con `periodos_entrenamiento [1..5]` y `periodo_referencia 6`; leer solo `pN_extrac.csv`; backtesting honesto en p6; guardar el preprocesador (encoders, scaler, variables) en el run del campeón; registrar con `mlflow.sklearn.log_model` y alias `@champion` sobre el run de esta corrida (como `register_champion` del profesor). Pendiente: aprobación y 3 decisiones (nombre del modelo registrado, muestra 10 %, historial MLflow).
- **11:40** El usuario **aprobó la fase 1** con las 3 recomendaciones: modelo registrado `propension_venta_financiera`, muestra 10 %, se conserva el historial de MLflow. Cambios (sin commit):
  1. `config/config.yaml`: + `periodos_entrenamiento: [1,2,3,4,5]`, + `periodo_referencia: 6`, se quitó `backtest_train_cutoff`; en `mlflow:` + `modelo_registrado` y `alias_champion: champion`.
  2. `src/preprocessing.py` `cargar_dataset`: lee solo `pN_extrac.csv` de los meses indicados (descarga de Drive si faltan) y **muestrea cada mes** antes de concatenar (menos RAM). Sin `periodos` lee todos los `p*_extrac.csv` (nunca `_data_extra` ni `_targets_extra`).
  3. `src/backtesting.py`: la única ola es p6 (`periodo_referencia`; opcional `periodos_backtesting`). El bloque agrega `gini_referencia` = 2·AUC−1. El encoding de categorías usa un diccionario (antes `enc.transform` fila por fila, muy lento); categoría no vista → −1, igual que antes.
  4. `src/registry.py`: `promover_campeon(campeon, datos, config, directorio)` ahora sigue a `register_champion` del profesor: usa el run de **esta** corrida, guarda `mlflow.sklearn.log_model` en `modelo/`, `preprocesador/preprocesador.pkl` (encoders, scaler, variables, columnas id/categóricas), `preprocesador/feature_columns.json`, `referencia/backtesting_referencia.json` (AUC y Gini en p6), registra y pone alias `@champion`. Si falla, la tarea falla (antes solo avisaba). `_hash_datos` hashea solo p1–p5 y una vez por corrida (antes leía los 2.8 GB por cada modelo).
  5. `dags/automl_dag.py`: `validar_datos` verifica p1–p6 con `asegurar_mes`; `registrar_experimentos` llama al nuevo `promover_campeon`. `src/training.py` (ruta sin Airflow) también.
- **11:12** Prueba rápida en el contenedor (1 % de muestra + regresión logística): lee p1–p5 (15 805 filas, 61 variables, ninguna `target_*`), backtesting solo en p6 → AUC 0.8132, Gini 0.6264. Imports y DAGs sin errores.
- **11:13** Lanzado el DAG `automl_venta_financiera` (run `manual__2026-12-03T11:13:22+00:00`) con la muestra del 10 %.
- **11:24** DAG **success** (~10 min: HPO 6.5 min, entrenamiento 1.5 min, backtesting 0.5 min). Salida en `data/output/manual__2026-12-03T11-13-22-00-00/` (no se versiona).
  - Resultados (AUC test → AUC p6, decay p6 %): xgb 0.858→0.841 (3.7) · lgbm 0.856→0.840 (4.3) · catb 0.852→0.832 (11.2) · svm_lineal 0.843→0.826 (1.0) · mlp 0.841→0.817 (2.3) · **lda 0.839→0.822 (0.9)** · naive_bayes 0.812→0.791 (1.7) · arbol 0.804→0.788 (4.8) · knn 0.658 (descartado: decay 34 %).
  - **Campeón: `lda`** por el criterio ya existente de `GetBestModel` (menor decay en backtest → AUC backtest → GEC; decisión D4 de P3). **Gini de referencia p6 = 0.6438** (≥ 50 % = "satisfactorio" según enunciado 4.3).
  - MLflow: `propension_venta_financiera` **v1** con alias **@champion** (run `729c8c1b`, tag `algoritmo=lda`). El run tiene `modelo/`, `preprocesador/preprocesador.pkl`, `preprocesador/feature_columns.json`, `referencia/`. `mlflow.sklearn.load_model("models:/propension_venta_financiera@champion")` carga OK.
- **Fase 1 terminada.** Pendiente: commit local (mostrar antes).
- **11:35** El usuario aprobó: commit **local** `4ad5f70` "feat(fase1): entrenamiento p1-p5, backtesting en p6 y alias @champion" (7 archivos). **Sin push** (`main` va 2 commits adelante de `origin/main`). El usuario recordó: **actualizar siempre la bitácora**.
- **11:50** El usuario dijo "procede fase 2". Se revisó `dags/inference_dag.py`, `src/inference.py` y el `inference_dag.py` del profesor, y se le presentó el plan de la fase 2 (sin tocar código). Hallazgos: la inferencia actual usa el nombre fijo `naive_bayes_gaussiano`, stage `Production`, un `.pkl` de respaldo y **re-ejecuta todo el preprocesamiento** para reconstruir scaler/encoders y verificar el AUC del parcial; el monitoreo está dentro del DAG de inferencia (el profesor lo separa en otro DAG disparado con `TriggerDagRunOperator`, `wait_for_completion=False`). Las categorías nuevas ya se manejan (→ −1). Pendiente: aprobación del plan.
- **12:00** El usuario **aprobó la fase 2** ("procede"). Cambios (sin commit):
  1. `src/inference.py`: `info_champion` + `cargar_campeon(config, version=None)` cargan por alias `@champion` (como `load_champion` del profesor) el modelo, `preprocesador/preprocesador.pkl` y `referencia/backtesting_referencia.json` del run del champion; se eliminó la carga por stage `Production` y el `.pkl` de respaldo. `construir_referencia(config, campeon)` ya **no re-ejecuta el preprocesamiento**: usa p6 completo con el preprocesador guardado, verifica el AUC en p6 contra el del entrenamiento (tolerancia 0.001), ajusta Platt en p6, guarda perfiles (crudo, preprocesado, score, grupos), volumen/fecha y `scores_p6.csv`, en `data/output/inference/referencia/v<versión>/` (una referencia por versión del champion). `cargar_mes` descarga de Drive si falta el mes.
  2. `dags/inference_dag.py`: forma del DAG del profesor: `validar_entrada → cargar_champion → preparar_referencia → preprocesar → generar_scores → posprocesar → registrar_mlflow`. La versión del champion se fija en `cargar_champion` y todas las tareas usan esa versión. Se **retiró la tarea `monitorear`** (vuelve como DAG propio en la fase 3, disparado al final). `registrar_mlflow` deja `meta.json` y `compute_logs.json` en la carpeta del mes (insumo del monitoreo).
  3. `config/config.yaml`: se quitaron `nombre_campeon`, `modelo_stage`, `ruta_modelo_respaldo`, `ruta_metadata_campeon`; `tolerancia_auc: 0.001`; `monitoreo_drift.meses_referencia: ["p6"]`.
  4. `.gitignore`: + `data/output/inference/referencia/**/scores_*.csv` (scores por cliente de la referencia por versión).
- **12:05** DAG sin errores de importación (7 tareas). Lanzada la inferencia de **p7** (run `inf_p7_fase2`).
- **12:10** p7 **success** (7/7 tareas). Referencia `referencia/v1/`: AUC p6 en inferencia 0.821894 vs entrenamiento 0.8219 → **coincide**; Gini 0.6438; tasa real p6 3.84 % vs probabilidad media calibrada 3.84 %. p7: 244 666 clientes, grupos suman 100 % (G1 = 5.00 %), run MLflow `64d1d4b2` con `lda` v1 @champion.
- **12:15** p11 **success**: 76 044 clientes (fecha 20230101), mismo champion v1; la referencia v1 se reutilizó (no se reconstruyó).
  - Dato: la VM de Docker tiene **7.8 GB de RAM** (límite de WSL), no los 16 GB de la laptop; uso ~2.8 GB en inferencia.
- `git status`: solo entran código y agregados (`resumen_grupos.csv`, `meta.json`, `compute_logs.json`, `referencia_resumen.json`); los scores por cliente y los `.pkl` quedan ignorados.
- **Fase 2 terminada.** Pendiente: commit local (propuesta: solo código; las salidas de las corridas oficiales se versionan después).
- **12:20** El usuario aprobó "sí, solo local": commit **local** `2948b7d` "feat(fase2): inferencia de cualquier pN con el modelo @champion" (5 archivos, solo código). **Sin push** (`main` va 3 commits adelante de `origin/main`). Las salidas de prueba de p7/p11 quedan sin versionar.
- **12:30** Decisión del usuario: PSI **0.10 / 0.25** (profesor + enunciado 4.3).
- **12:40** Revisión para la fase 3 (sin tocar código): enunciado 4.3 (indicadores, umbrales, matriz de migración con `pd.crosstab(..., normalize="index")`, diagnóstico cruzado), `monitoring_dag.py` del profesor (4 etapas en paralelo raw/preprocessed/score/grupo_ejec + consolidar), contrato de la clase 13 min 154 (`mon_lvl_1`: modelo, fecha, nivel, variable, indicador, valor; `mon_lvl_2`: sin variable; "base de datos de monitoreos"), tablero (histórico que solo crece, llave partición + modelo; "target con rezago: cuando llega el resultado de la campaña se completan Gini…"). La guía de datos solo fija rezago para `cancela_3m` (3 meses, modelo 3); para el modelo 1 no hay rezago fijado → decisión del usuario. Se presentó el plan de la fase 3; pendiente aprobación y rezago.
- **12:50** El usuario preguntó si las exclusiones eran invento. Verificación: (a) "error del monto" es del modelo 2 (tabla 4.3) y el enunciado limita a 1 integrante al modelo 1 → **sigue al profesor**; (b) **corrección:** el "PSI de variables ponderado por importancia" **sí está en el tablero S13 del profesor** ("Indicadores de alerta principales: PSI del score y PSI de variables ponderado por importancia"), y el enunciado dice que los indicadores se basan en ese tablero → **se incluye** en la fase 3. También el tablero dice "Performance y negocio usan el último periodo con target disponible (columna medición)", que respalda el diseño del rezago.
- **13:00** El usuario **aprobó la fase 3** con PSI ponderado incluido y **rezago de 1 mes** (propuesta propia). Cambios (sin commit):
  1. `src/monitoreo.py` (nuevo): indicadores nivel 1 (`drift_variables`: PSI crudo y preprocesado por variable, variación de nulos, **PSI ponderado por importancia**; `drift_score`: PSI/KL/media del score, volumen por bucket vs mes anterior, **matriz de migración** con `pd.crosstab(..., normalize="index")` y variación de la diagonal; `drift_grupos`: PSI de grupos con cortes fijos de p6; `operativo`: volumen vs mes anterior, fecha esperada, duración, CPU, RAM) y nivel 2 (`performance_y_negocio`: Gini y caída vs 64.4 %, O/E global y por decil, variable-target de las 5 más importantes, orden de grupos, valor de negocio top 20 % y caída sostenida 2 meses). `construir_referencia_monitoreo`: importancia por **permutación** (AUC, muestra de 20 000 filas de p6, sirve para cualquier algoritmo), tramos variable-target y valor de negocio de p6 → `referencia/v<N>/referencia_monitoreo.json`. `diagnostico_cruzado` (4 casos del enunciado). Histórico con reemplazo por llave fecha + modelo.
  2. `dags/monitoring_dag.py` (nuevo): `monitoreo_venta_financiera`: `preparar → [drift_variables, drift_score, drift_grupos, operativo, performance] → consolidar`. Salida en `data/monitoring/<mes>/`: `mon_lvl_1_<mes>.csv`, `mon_lvl_2_<mes medido>.csv`, `diagnostico_<mes>.json`; históricos `data/monitoring/historico_mon_lvl_{1,2}.csv`. Run de MLflow `etapa=monitoreo` enlazado al de inferencia.
  3. `dags/inference_dag.py`: + tarea `disparar_monitoreo` (`TriggerDagRunOperator`, `wait_for_completion=False`), como el profesor.
  4. `config/config.yaml`: `monitoreo_drift.umbrales_psi/kl` → **[0.10, 0.25]**; bloque nuevo `monitoreo:` (rezago 1, umbrales del enunciado 4.3, diagnóstico cruzado, runbook de acciones por indicador). Propuestas propias marcadas: rezago 1 mes, `negocio_caida_relativa` 10 %, `nulos_pp` [5, 10], `min_clientes_tramo` 500, tramo relevante ≥ 5 %.
- **13:10** Los 3 DAGs cargan sin errores. Primera prueba: monitoreo de p7 (run `mon_p7_t1`). Nota: el primer `trigger` no se registró porque el DAG nuevo estaba pausado; se volvió a lanzar y se despausó.
- **13:15** Monitoreo de p7 **success** (7 tareas, ~30 s). Nivel 1: PSI score 0.0027, PSI ponderado 0.0028 (verde), 1 variable ámbar (`senthtml_1m`). Nivel 2: no aplica (p6 es la referencia). Se corrigió `peor_estado` (`info` < `verde`).
- **13:25** Cadena completa con **p8**: la inferencia disparó sola el monitoreo. Nivel 1 de p8: PSI score 0.0054, PSI ponderado 0.016 (sin drift); variables rojas `ctd_camptototrcnl06m` (0.69), `ctd_sms_received` (0.30), `senthtml_1m` (0.29); diagonal de migración −3.4 pp (ámbar). Nivel 2 de **p7**: Gini 62.7 % (caída 1.7 pts, verde), O/E global 0.92 (verde), orden de grupos 97.8 % (verde), valor incremental ámbar. Diagnóstico: "Todo en orden".
- **13:30 HALLAZGO:** O/E **por decil** sale rojo en casi todos los deciles (0.06 a 1.77), incluso en p6. Causa: la calibración heredada de la P3 (Platt sobre `arcsinh(log-odds)`) se diseñó para GaussianNB (log-odds extremos); con `lda` deforma las colas. Prueba en p6: arcsinh+Platt O/E por decil 0.07…1.92; Platt sobre log-odds 0.15…1.40; `predict_proba` de LDA 0.58…1.59 (global 0.83). Se propone al usuario cambiar el método de calibración (pendiente de aprobación).
- **Corrección de horas:** las horas de las entradas del 2026-12-03 entre "11:00" y "13:30" se tomaron del reloj de Airflow, que está en **UTC**. La hora de Lima es UTC−5: corresponden aproximadamente a 06:00–08:30. Desde aquí se anota la **hora de Lima**.

### 2026-12-03 07:50 (Lima) — CIERRE DE SESIÓN (el usuario continúa más tarde)

**Dónde quedamos:** fase 3 programada y probada (p7 y p8 de punta a punta). **Falta la aprobación del usuario** para cambiar la calibración (ver el hallazgo de las 13:30 UTC arriba).

**Cambios SIN commit (no perder):**
- Código: `src/monitoreo.py` (nuevo), `dags/monitoring_dag.py` (nuevo), `dags/inference_dag.py` (+ `disparar_monitoreo`), `config/config.yaml` (PSI 0.10/0.25 + bloque `monitoreo:`), `BITACORA.md`.
- Salidas de prueba (no versionar todavía): `data/monitoring/` (p7, p8, históricos), `data/output/inference/p7`, `p8`, `p11`, `referencia/v1/`.

**Estado de los servicios:** Docker arriba con postgres, mlflow, airflow-webserver y airflow-scheduler (proyecto `p2-automl-paralelo-con-backtesting-temporal`). Los contenedores del Parcial y de la P3 están detenidos. Champion: `propension_venta_financiera` **v1** (`lda`) con alias `@champion`. Los 3 DAGs están despausados: `automl_venta_financiera`, `inferencia_venta_financiera`, `monitoreo_venta_financiera`.

**Próximos pasos, en orden:**
1. Pedir al usuario la decisión sobre la calibración. Propuesta: **isotónica** ajustada en p6 (`config.yaml`: `calibracion: isotonica`, con opción `platt` para volver a la P3). Toca `ajustar_calibrador`/`aplicar_calibrador` en `src/inference.py`. Hay que **borrar `data/output/inference/referencia/v1/`** para que se reconstruya con el calibrador nuevo, y borrar `data/monitoring/` y las salidas de prueba de inferencia.
2. Correr en orden la inferencia de p7, p8, p9, p10, p11 y p12 (cada una dispara su monitoreo). **Esperar a que termine cada mes antes del siguiente**: la migración y el nivel 2 usan el mes anterior. Comando: `docker compose exec -T airflow-scheduler airflow dags trigger inferencia_venta_financiera -c '{"mes": "p7"}'`.
3. Revisar los resultados (esperado: p11 → alerta roja de volumen −76 %) y hacer el commit local de la fase 3, mostrándolo antes. Sin push.
4. Fase 4: política del gatillo en `config.yaml` (D20). Fase 5: challenger. Fase 6: aprobación y rollback. **Meta: fases 4–6 antes del sábado 05/12 10:00.**

**Para monitorear un run sin errores:** `airflow dags list-runs -d <dag> -o plain` trae la columna `conf` con espacios; mejor revisar si existe `data/monitoring/<mes>/diagnostico_<mes>.json`, o `airflow tasks states-for-dag-run <dag> '<logical_date>'` (con la fecha, no con el run_id).

### 2026-12-03 20:06 (Lima) — REINICIO DE SESIÓN
- El usuario volvió y pidió leer la bitácora. Archivos intactos (`src/monitoreo.py`, `config/config.yaml`, `dags/monitoring_dag.py`); fase 3 sin commit, como se dejó.
- **Docker Desktop no está corriendo** (`failed to connect to the docker API`): el usuario debe abrirlo y luego `docker compose up -d` en la carpeta del repo. Los datos de Postgres y MLflow persisten (volumen `pg_data` y `mlflow/mlflow.db`).
- Pendiente: decisión sobre la calibración isotónica.
- El usuario preguntó si la isotónica sigue al profesor o es un acomodo. Verificación: (a) el profesor no fija método de calibración; el enunciado (línea "Material de consulta") remite a la **"guía de scikit-learn y calibration_curve"**, que cubre sigmoide (Platt) e isotónica; (b) **ojo:** la decisión **D10 de la P3 descartó la isotónica** ("escalonada, vuelve a crear empates") y el enunciado exige consistencia con la P3 y que todo cambio se documente. Se le explicó al usuario; la isotónica solo procede si no rompe los 10 deciles del score (verificable con Docker arriba) y documentando el cambio de D10.

- **20:20** Docker arriba (`docker compose up -d`). **Prueba de calibración en p6/p7** con el champion `lda` v1:
  - Isotónica: 79 valores distintos en p6 (empates), pero **mantiene 10 deciles** (9 cortes; deciles de 8.8 % a 10.9 %); O/E por decil p6 = 1.00 en todos, p7 = 0.89…1.08; AUC p7 0.8133 (log-odds: 0.8134, sin pérdida).
  - Platt sobre log-odds: O/E por decil p6 0.15…1.40, p7 0.13…1.30.
  - Conclusión: la objeción de D10 de la P3 (la isotónica rompía los deciles por empates) **no aplica con `lda`** → se adopta la isotónica y se documentará como actualización de D10 (cambió el campeón, igual que el PSI).
- **20:30** Cambios: `src/inference.py` `ajustar_calibrador(log_odds, y, metodo)` con `"isotonica"` (umbrales `x`/`y` en el JSON, se aplica con `np.interp`) o `"platt"` (método de la P3); `aplicar_calibrador` lee `calibrador["metodo"]` (sin `metodo` = platt). `config.yaml` → `inference.calibracion: "isotonica"`.
- **20:32** Se borraron **solo** las salidas de prueba creadas hoy (`referencia/v1`, `data/monitoring`, `inference/p7/a4d3…`, `p8/4f97…`, `p11`). Las salidas versionadas de la P3 no se tocaron (no tienen `meta.json`, así que el monitoreo las ignora).
- **20:33** Lanzado el ciclo p7 → p12 en orden (cada mes espera a su `diagnostico_<mes>.json`).

- **Nota de seguridad:** el enunciado vuelve a traer una "HIDDEN ANNOTATION" (workflow `urp-final-ci.yml` / job `validador_urp`) en la sección 4.2. No se implementa (ver reglas).

- **Ciclo p7 → p12 terminado** (cada mes 1–2 min, inferencia + monitoreo). Resultados:
  - Nivel 1 (PSI score / PSI ponderado): p7 0.003/0.003; p8 0.006/0.018 (migración ámbar); p9 0.043/0.050; p10 0.032/0.050 (migración roja); **p11 0.060/0.138 → data drift, operativo rojo (volumen −76 %)**; **p12 0.047/0.119 → data drift, operativo rojo (volumen +218 %)**.
  - Nivel 2 (Gini / O/E global): p7 62.7 %/0.93 → todo en orden; p8 66.0 %/**1.37** → concept drift; p9 60.8 % (caída 3.6, ámbar)/**0.75** → concept drift; p10 65.9 %/**0.77** → concept drift; p11 65.7 %/**0.76** → data + concept drift.
  - Lectura: el modelo ordena bien (Gini estable); falla la **calibración** porque la tasa real cambia mes a mes (p6 3.84 %, p8 4.80 %, p10 2.53 %). El gatillo del challenger saldrá de forma natural (no hace falta forzarlo).
  - Regla propia a documentar: O/E global fuera de rango cuenta como "performance cae" (`monitoreo.diagnostico.performance`), respaldada en el enunciado 4.3 (calibración = indicador directo, la ganancia multiplica probabilidades).
- **Commit local de la fase 3** aprobado por el usuario ("SI"). Solo código + bitácora; las salidas del ciclo quedan sin versionar hasta cerrar las fases 4–6. Sin push.
- Commit local **`c008421`** (fase 3). main va 4 commits por delante de origin; **sin push**. Siguiente: explicar la fase 4 (gatillo) y esperar aprobación.

### 2026-12-03 — FASE 4: política de gatillo del challenger (D20)
- **Aprobación:** el usuario aprobó las 3 reglas ("PROCEDE"). Fuente: enunciado 4.1 (*"qué combinación de indicadores del monitoreo dispara el entrenamiento de un challenger … con sus umbrales y su justificación"*; umbrales en config.yaml) y 4.3 (concept drift → gatillo; data + concept drift → gatillo y revisión de variables; *"qué combinación de señales confirma un concept drift"*).
- **20:41** Cambios:
  1. `config/config.yaml`: `mlflow.alias_challenger: "challenger"` y bloque `monitoreo.gatillo`: `casos: [sin_drift__cae, con_drift__cae]` (del enunciado), `meses_confirmacion: 2` (regla 1), `gini_caida_inmediata_pts: 5` (regla 2, umbral rojo de 4.3), `bloquear_si_pendiente: true` (regla 3, un solo @challenger). Las reglas 1–3 son **decisión del grupo dentro de la libertad de 4.1**.
  2. `src/monitoreo.py`: `historial_diagnosticos` (lee los `diagnostico_<mes>.json` del mismo champion), `ruta_pendiente`, `evaluar_gatillo`.
  3. `dags/monitoring_dag.py`: `consolidar` devuelve el run de MLflow; tarea nueva **`evaluar_gatillo`** (después de consolidar) → `data/monitoring/<mes>/gatillo_<mes>.json`; si dispara, crea `data/monitoring/challenger_pendiente.json` (la borrará la decisión de la fase 6); tags `gatillo_disparado/regla/bloqueado/motivo` + artefacto en el run de monitoreo de MLflow. Pendiente = marca o alias @challenger en el Registry.
- **Prueba** (re-monitoreo p8 → p12, todas las tareas OK, tags verificados en MLflow):
  - p8 (mide p7): no dispara. p9 (mide p8): no dispara (solo 1 mes con concept drift).
  - **p10 (mide p9): DISPARA** — regla 1, concept drift confirmado en p8 y p9.
  - p11 y p12: la regla 1 se cumple pero quedan **bloqueados** (regla 3: challenger pendiente desde p10).
  - La regla 2 no se activa con estos datos (peor caída 3.6 pts).
  - El gatillo salió **de forma natural**, sin forzarlo.
- **Pendiente:** mostrar el commit local de la fase 4 al usuario; luego explicar la fase 5 (entrenamiento del challenger, D21).
- Commit local **`4dded3b`** (fase 4), sin push. Siguiente: explicar la fase 5 (challenger, D21) y esperar aprobación.

### 2026-12-03 — FASE 5: challenger, comparación y decisión (D21)
- **Aprobación:** el usuario aprobó ("PROCEDE") con la condición de no salirse del enunciado. Fuente: 4.1 (*"Estrategia de reemplazo: cómo compite el challenger con el champion (ventana de datos, backtest, comparación en la métrica de negocio, convivencia o modo sombra) y qué pasa si pierde. Cada decisión queda trazada en el gestor de experimentos"*; margen de aceptación en config.yaml; alias champion y challenger). **Decisión del grupo** (libertad de 4.1): ventana de 5 meses + 1 de referencia corrida en el tiempo, margen de Gini +1 pt, ganancia del top 20 % no peor. El O/E en verde usa el umbral de 4.3. Sin modo sombra (el enunciado lo da como opción).
- **21:25** Cambios:
  1. `config/config.yaml`: bloque `monitoreo.challenger` (`ventana_meses: 5`, `aceptacion`: `gini_margen_pts: 1.0`, `oe_en_verde`, `negocio_no_peor`).
  2. `src/challenger.py` (nuevo): `ventana_challenger`, `aplicar_politica`, `comparar_y_decidir` (champion y challenger puntúan el mes de comparación con su propio calibrador; JSON en `data/monitoring/challenger/comparacion_v<N>.json`; run de MLflow `etapa=comparacion_challenger`; tags en la versión del Registry; si pierde: borra `@challenger` y la marca de pendiente; si gana: marca `esperando_aprobacion`).
  3. `src/registry.py`: `promover_campeon(..., alias=None)` (registra como @challenger sin tocar @champion; tag `rol` = alias).
  4. `src/inference.py`: `construir_referencia` usa el `periodo_referencia` de la versión (p6 para v1; el challenger trae el suyo).
  5. `dags/automl_dag.py`: `_cargar_config(ctx)` aplica la ventana del challenger si `conf.modo == "challenger"`; alias según el modo; tarea nueva `comparar_challenger` (no hace nada en el entrenamiento normal; si el AutoML no deja candidato, pierde y libera el gatillo).
  6. `dags/monitoring_dag.py`: `evaluar_gatillo → hay_gatillo (ShortCircuit) → disparar_challenger` (TriggerDagRunOperator a `automl_venta_financiera`, `wait_for_completion=False`).
- **Prueba: 3 ciclos completos y naturales** (gatillo → AutoML challenger → comparación → decisión), sin forzar nada:
  | Gatillo | Challenger | Entrena / ref | Compara en | Gini ch vs champ | O/E ch | Ganancia top 20 % ch vs champ | Decisión |
  |---|---|---|---|---|---|---|---|
  | p10 | v2 svm_lineal | p3–p7 / p8 | p9 | 65.0 vs 60.8 ✅ | 0.61 ❌ | −135 050 vs −382 050 ✅ | **pierde** (calibración) |
  | p11 | v3 svm_lineal | p4–p8 / p9 | p10 | 66.6 vs 65.9 ❌ (+0.7 < 1) | 1.01 ✅ | −691 800 vs −747 800 ✅ | **pierde** (Gini) |
  | p12 | v4 naive_bayes_gaussiano | p5–p9 / p10 | p11 | 61.0 vs 65.7 ❌ | 1.00 ✅ | −66 950 vs −43 450 ❌ | **pierde** (Gini, negocio) |
  - Champion sigue siendo **v1 (lda)**. Sin `@challenger` vigente, sin marca de pendiente. Referencias v2, v3 y v4 creadas en `data/output/inference/referencia/`.
- **PENDIENTE (decisión del usuario):** ningún challenger ganó, y la fase 6 debe demostrar aprobación y reversión. Opciones presentadas al usuario (sin cambiar nada todavía). Commit de la fase 5 pendiente de mostrar.
- Commit local **`6aedfae`** (fase 5), sin push. Usuario pregunta si la opción A (simulacro de aprobación) está dentro del enunciado.

### 2026-12-03 (noche) — FASE 6: aprobación humana y reversión (CD)
- **Aprobación:** el usuario aprobó ("APROBADO" / "HAGAMOSLO IGUAL, EL SÁBADO LE PREGUNTARÉ AL PROFESOR"). Fuente: 4.1 (*"el modo de aprobación (manual o automático) se declara en config.yaml"*), sección CD/CT (*"quién aprueba el reemplazo y en qué punto, y cómo se revierte… un DAG de aprobación del challenger que la persona responsable dispara…"*), rúbrica (*"demostrado (automático, manual, aprobación y reversión)"*). **Propuesta propia:** alias `@champion_anterior` para revertir; aprobar una versión rechazada exige motivo.
- **Interpretación a confirmar con el profesor:** el enunciado solo autoriza explícitamente *forzar el gatillo*. Como ningún challenger ganó, la aprobación se demuestra con una **decisión humana documentada contra la recomendación de la política** (v3). La política no se modificó.
- Cambios:
  1. `config/config.yaml`: `mlflow.alias_champion_anterior`, `monitoreo.challenger.modo_aprobacion: manual` (opción `automatico`).
  2. `src/challenger.py`: `aprobar`, `rechazar`, `revertir`, `registrar_evento` (run MLflow `etapa=cd_aprobacion` + `data/monitoring/challenger/historial_champion.json`); en modo `automatico`, el challenger que gana se aprueba solo.
  3. `dags/approval_dag.py` (nuevo): DAG `aprobacion_challenger` (`validar_solicitud → ejecutar_accion`; conf: accion, version, responsable, motivo; owner `mlops-mcd402`, sin reintentos).
  4. Monitoreo con la referencia **de cada versión**: `construir_referencia_monitoreo` usa el mes de referencia de la versión; `preparar` arma la referencia del modelo que puntuó el mes medido (nivel 2); la migración se reinicia si el mes anterior lo puntuó otra versión; el diagnóstico y el gatillo cuentan solo los meses del mismo modelo (`modelo_medido`).
- **Prueba de regresión:** monitoreo de p8 da los mismos valores (PSI pond. 0.01814, Gini 62.66, O/E 0.934).
- **Demostración** (todo trazado en MLflow y en el historial):
  1. `aprobar` v3 **sin motivo** → falla: *"La política rechazó v3: aprobarla exige un motivo escrito"* (protección).
  2. `aprobar` v3 con motivo → `@champion` = v3, `@champion_anterior` = v1, decisión `aprobado_contra_politica`.
  3. Inferencia p12 con **v3** → monitoreo: nivel 1 contra la referencia de v3 (p9; PSI pond. 0.264); nivel 2 de p11 medido con la referencia de v1 (Gini 65.7, O/E 0.76, igual que antes). El gatillo no usa meses de v1 para v3.
  4. `revertir` → `@champion` = v1 (v3 queda con decisión `revertido`).
  5. Inferencia p12 de nuevo con **v1** → el gatillo de v1 se disparó otra vez (concept drift p10 y p11, sin pendiente): **challenger v5** (naive_bayes_gaussiano, misma ventana que v4) → **pierde** (Gini 61.0 vs 65.7, negocio peor). Comportamiento correcto de la política.
- **Estado final:** `@champion` = **v1 (lda)**; v2–v5 rechazados (v3: aprobado y revertido); sin `@challenger` ni pendiente.
- Commit local **`690334e`** (fase 6), sin push. **Fases 0–6 cerradas.** (Corrección: el corte "fases 0–6 para el 05/12" es una propuesta del plan, no un requisito del profesor; falta confirmar qué pide la Práctica 4.)
- **Pendiente:** el usuario debe confirmar qué pide el profesor para el avance del 05/12 (enunciado de la Práctica 4). El enunciado del Proyecto Final solo fija la entrega del 12/12.
- **Resuelto (transcripciones):** qué es la Práctica 4 del 05/12. Clase 13 (21/11): *"La cuarta práctica en realidad va a ser como la segunda práctica: una revisión del avance del trabajo final con preguntas"*. Clase 14 (28/11): *"la cuarta práctica no es más que una entrega parcial del final, tal cual hicimos con la segunda práctica"*. **No fija un alcance mínimo**: evalúa el avance y si se entiende lo que falta. Recomendación: push antes del sábado + resumen de estudio para las preguntas + (opcional) adelantar el CI.

### 2026-12-03 (noche) — Revisión del material del curso (chats, diagramas, arquitectura, tablero)
- **HALLAZGO CRÍTICO (fase 6):** la aprobación del v3 "contra la política" **contradice al profesor**. PDF `docs/ARQUITECTURA/Arquitecturas MLOps S14.pdf`: *"Champion / challenger: el challenger se evalúa contra el champion con una política … y solo lo reemplaza si la supera. Carteras de modelos batch, como el Proyecto Final."* Notas `docs/DIAGRAMA/CI_CD_CT-EXPLICACION.txt`: *"El reemplazo del champion es una política, no una decisión manual. El challenger solo entra si supera la política de aceptación."* El humano aprueba un challenger que **ganó**. **Propuesta de corrección (pendiente de aprobación):** `aprobar` solo acepta versiones que ganaron; demostrar con el método del profesor (README de su repo: *"Romper el gate a propósito: subir cd.auc_minimo a 0.99"*): margen bajado a propósito en una corrida de demostración declarada → v3 gana → aprobación humana → reversión → margen vuelve a 1.0.
- **Tablero en el avance:** `docs/DIAGRAMA/Nuevo Documento de texto.txt` (clase 14): *"La Tarea 4 (avance del Proyecto Final) pide una cartera de tres modelos con su tablero"* → para 1 integrante: modelo 1 + tablero. Estructura de referencia: `docs/TABLERO/` (Resumen de cartera; 1 Control de ejecución; 2 Performance; 3 Negocio; 4 Operativo; "un tablero que no lleva a una acción no sirve").
- **Confirmaciones:** challenger = opción (1) del profesor ("mismas variables con cosechas más recientes"); contrato `mon_lvl_*` coincide; CI = pytest → imagen → DAGs; límites de GitHub (6 h/job, 16 GB) para D23; modo sombra = patrón alternativo, no obligatorio.
- **Orden propuesto:** 1) corregir fase 6, 2) fase 7 tablero antes del sábado, 3) push el viernes, 4) CI, 5) docs.

### 2026-12-03 (noche) — Lectura completa de las clases 11, 13 y 14 (sin cambios de código)
- Leídas completas las transcripciones de las clases 11, 13 y 14, además de los manuales, el repo del profesor, los diagramas, el tablero y el PDF de arquitecturas.
- **Confirma la corrección de la fase 6.** Clase 13: *"puedes tener un modelo que le gane al modelo actual en todos los aspectos, pero igual alguien tiene que dar el doble check manual para que recién se promueva"* y *"lo normal es que nada de esto llegue a producción de forma automática"*. El humano aprueba un challenger que **ganó**; no se aprueba contra la política.
- **Las dos políticas (clase 13):**
  - Gatillo: *"la mezcla de los indicadores debe gatillar el reentrenamiento automáticamente"*.
  - Aceptación: *"más organizacional… reutilizar el componente de get_best_model… agregarle una capa de backtesting"*.
- **Sabores de reentrenamiento (clase 13):**
  1. Mismas variables con cosechas más frescas: **la que usamos**.
  2. Nuevas variables.
  3. Redefinir el target: *"preferible hacerlo manual"*.
- **Tablero (clase 13):**
  - Es un *"visual storytelling"*: inicio (indicadores), nudo (problemas) y desenlace (acciones). Lleva umbrales por nivel de acción y un *"call to action"*.
  - Se publica en GitHub Pages como *"html interactivo"*. Los datos de monitoreo pueden ir en GitHub: *"no es mucha data"*.
  - Agrupar los archivos *"según los eventos que desencadenan la actualización"*.
  - Elementos que mostró:
    - Control de ejecución: PSI del score y de las variables, matriz de transición y variabilidad de volumen.
    - Performance: AUC/Gini frente al backtest y orden de grupos.
    - Evolutivo de la tasa de venta por grupo.
    - Antigüedad del dato: *"desde hace 2 meses no se actualiza"*.
    - Valor incremental del negocio.
    - Operativo.
- **Evaluación (clase 13):** *"Lo que quiero evaluar es si el pipeline completo ha funcionado"*.
- **Clase 11:**
  - Elección de la referencia y número de bins.
  - PSI de categóricas con tablas de frecuencia, y nulos como indicador aparte.
  - Runbook L1→L3, con las acciones finales *"salgamos con lo que tenemos / utilicemos el score del mes pasado / reprocesar y salir un día después"*.
  - El reentrenamiento es *"una de las tantas opciones"* del runbook.
  - Trazabilidad: *"hashear la versión de Docker… la versión de código… todo en Git"*.
  - Monitoreo centralizado o descentralizado: *"tendrían que explicarme por qué"*.
- **Verificado en el código:** PSI/KL de categóricas, % de nulos, git_commit y config_hash: **OK**.
- **Error encontrado:** `docker-compose.yml` no define `DOCKER_IMAGE`. El tag `docker_image` de MLflow guarda el valor por defecto `automl-venta-financiera:latest` (`src/registry.py:154`) en vez de la imagen real `automl-mcd402:latest`. Corrección propuesta (pendiente de aprobación): agregar `DOCKER_IMAGE: automl-mcd402:latest` al entorno común del compose.

### 2026-12-03 22:30 (Lima) — Corrección de la fase 6 aplicada y demostración declarada
- **Aprobado por el usuario ("OK").** Cambios:
  1. `src/challenger.py`:
     - `aprobar` solo acepta `comparacion = gana`; se elimina "aprobado_contra_politica".
     - La corrida de comparación registra los tags `politica_gini_margen_pts` y `demostracion`.
  2. `dags/automl_dag.py`: pasa `demostracion` desde el conf.
  3. `dags/approval_dag.py`: descripción corregida.
  4. `docker-compose.yml`: `DOCKER_IMAGE: automl-mcd402:latest`; contenedores de Airflow recreados, sin errores de importación.
- **Prueba de protección:** el DAG `aprobacion_challenger` con v3 falla con *"v3 no supero la politica de aceptacion (comparacion=pierde): no se puede aprobar."* ✅
- **Demostración declarada** (run `demo_challenger_p11_margen05`):
  - Configuración: `gini_margen_pts` bajado a 0.5 a propósito, gatillo forzado en p11 (el enunciado permite forzar el gatillo).
  - Resultado: el challenger **v6** (naive_bayes_gaussiano, entrenado con p5–p9 y referencia p10) **PIERDE**.

    | Criterio | Champion v1 | Challenger v6 | Umbral | ¿Cumple? |
    |---|---|---|---|---|
    | Gini | 65.70 | 60.99 | 66.20 | ✗ |
    | O/E | — | 1.005 | — | ✓ |
    | Ganancia top 20 % | −43 450 | −66 950 | — | ✗ |

  - Se aplica la política: v6 queda `rechazado_por_politica` y el champion sigue en v1.
  - **No se forzó nada más.** El margen se restauró a 1.0.
- **Estado:** `@champion` = v1; sin `@challenger` ni `@champion_anterior`; sin pendiente. La demostración anterior (v3 aprobado contra la política) queda **reemplazada**; el historial no se reescribe.
- **Decisión del usuario:** la ruta aprobar → revertir se evidencia con tests automáticos (fase 8) y se consulta con el profesor el sábado. Precisión: el "romper el gate a propósito" del README del profesor **sube** el umbral para mostrar el bloqueo; no se baja la política para dejar pasar un modelo peor.
- Commit local **`bc9c222`** (corrección de la fase 6), sin push. main va 8 commits por delante de origin.

### 2026-12-03 (noche) — ¿Por qué ningún challenger gana? Análisis + lectura de P2, Parcial y P3
- **Pregunta del usuario:** ¿pierde por los modelos que eligió? **No.** Compiten 9 modelos (xgb, lgbm, catb, lda, nb, mlp, árbol, knn, svm) y xgb/lgbm siempre tienen el mejor AUC de backtest.
- **Causa: el criterio D8 de GetBestModel** (`src/evaluation.py:155`) elige el **menor `avg_decay_pct`** (estabilidad) y solo desempata con el AUC. Premia al más estable, no al que mejor predice; un decay negativo (rinde mejor por azar en el OOT) gana.

  | Ventana | Elegido | AUC backtest del elegido | AUC backtest de xgb |
  |---|---|---|---|
  | p1–p5 → p6 (champion v1) | lda | 0.822 | 0.841 |
  | p3–p7 → p8 (v2) | svm | 0.833 | 0.849 |
  | p4–p8 → p9 (v3) | svm | 0.820 | 0.847 |
  | p5–p9 → p10 (v4–v6) | naive bayes, decay −1.32 | 0.808 | 0.861 |

- **Incoherencia:** la selección busca estabilidad y la aceptación (D21) exige Gini +1. v4 = v5 = v6 porque el proceso es determinista: repetir la ventana no cambia nada. v2 perdió por O/E (0.61), que es un tema de calibración aparte.
- **Fuentes** (`docs/[PRÁCTICA 2]…`, `docs/[PARCIAL]…`, `docs/[PRÁCTICA 3]…`):
  - **P2 §7:** *"…además tener el menor decay promedio en las olas de backtesting"*. Era **obligatorio en la P2**.
  - **Parcial §2:** *"GetBestModel() se rediseña según la Sección 8"*.
  - **Parcial §8:** *"La lógica de GetBestModel() es una decisión de diseño del grupo (D8)… El grupo decide qué factores considera, cómo los combina… La única condición es que la métrica primaria de negocio forme parte del criterio."* **Desde el parcial es libre.**
  - **Parcial §17:** *"Si el grupo cambia una decisión anterior, debe justificarlo en docs/decisiones_diseno.md."* La **P3 §2** dice lo mismo.
  - **Parcial §5.3:** el criterio del challenger lo define el grupo ("margen mínimo en la métrica de negocio, estabilidad en backtesting o ambos").
  - **Clase 13:** aceptación = *"reutilizar get_best_model… capa de backtesting"*.
- **Conclusión:** cambiar el criterio principal de D8 **está permitido**, con justificación escrita en `decisiones_diseno.md`. Propuesta pendiente de aprobación.
- **Seguridad:** los 3 `.docx` nuevos en `docs/` **no estaban en `.gitignore`**. No se han subido. Propuesta: agregar `docs/\[PR*.docx` y `docs/\[PARCIAL\]*.docx`.
- **Fuente definitiva (código del profesor):** `docs/pipeline-inferencia-monitoreo-urp-mcd-mlops-2602/src/training.py:153-159`. El campeón se elige con `if r["decay_pct"] < decay_threshold:` (el decay es **filtro**) y `r["auc_test"] > champion["auc_test"]` (gana el **mayor AUC**). `dags/training_dag.py:78-79` agrega: *"ninguno pasa el umbral de decaimiento: se toma el mejor AUC test"*. La propuesta de D8 sigue el mismo patrón del profesor.
- Se **retira** el "refuerzo de la métrica de negocio como filtro" (era invención propia, sin fuente). La métrica de negocio sigue en el criterio como desempate (Parcial §8) y decide en la aceptación del challenger (D21: "negocio no peor").

### 2026-12-03 23:25 (Lima) — D8 actualizada + ciclo natural: el challenger GANA
- **Aprobado por el usuario ("SI").** Cambios:
  1. `src/evaluation.py`: el decay pasa a ser filtro y gana el mayor `avg_auc_backtest`, con la GEC como desempate. Si todos tienen drift severo, se elige explícitamente el de menor decay (P2 §7 conservada).
  2. `src/training.py`: comentario actualizado.
  3. `docs/decisiones_diseno.md`: nueva sección "D8 — Actualización" con evidencia y fuentes.
  4. `.gitignore`: se protegen `docs/[PR*.docx` y `docs/[PARCIAL]*.docx`.
- **Ciclo natural, sin forzar nada:**
  - Se volvió a correr el monitoreo de p12 y el gatillo se disparó solo (regla 1: concept drift en p10 y p11).
  - Lanzó `automl_venta_financiera` en modo challenger: entrena p5–p9, referencia p10, compara en p11. Duró 10 min.
- **Resultado: challenger v7 = xgb → GANA** toda la política de aceptación (margen 1.0, sin demostración):

  | Métrica en p11 | Champion v1 (lda) | Challenger v7 (xgb) | Umbral | ¿Cumple? |
  |---|---|---|---|---|
  | Gini | 65.70 | **71.89** (+6.2 pts) | 66.70 | ✓ |
  | O/E | 0.761 | **0.921** | 0.9–1.1 | ✓ |
  | Ganancia top 20 % | −43 450 | **+13 050** | −43 450 | ✓ |
  | Valor incremental | 487 597 | 544 097 | — | — |

- **Estado:** `@challenger` = v7, `challenger_pendiente.json` en `esperando_aprobacion`. Falta la **aprobación humana** (modo manual, DAG `aprobacion_challenger`).

### 2026-12-04 03:05 (Lima) — Búsqueda en todo el material: ¿qué dice el profesor sobre la reversión? (sin cambios de código)

- **Motivo:** el usuario preguntó si el profesor indica cómo demostrar la reversión. Antes se había dicho que el simulacro de reversión era "propuesta propia" y que podía bastar con tests. **Eso era impreciso; se corrige.**
- **Hallazgos (citas textuales):**
  - Enunciado §4.4: el CD/CT documenta "quién aprueba el reemplazo y en qué punto, **y cómo se revierte**. Se documenta en docs/ y **se demuestra con los DAG del proyecto** (por ejemplo, un DAG de aprobación del challenger que la persona responsable dispara desde un botón del tablero)".
  - Rúbrica del enunciado: "CD/CT documentado y **demostrado (automático, manual, aprobación y reversión)**".
  - PDF S14 (Arquitecturas MLOps): "Aprobación humana: en todos los patrones se define quién aprueba el paso a producción, con qué evidencia **y cómo se revierte**". Blue/green: "se puede volver atrás de inmediato".
  - Clase 11 (transcripción): plan de contingencia, "podías utilizar el del mes anterior, el mejor del mes anterior".
  - Enunciado (referencias): "Champion y challenger con alias: MLflow Model Registry". El código del profesor mueve el champion con `set_registered_model_alias` (src/registry.py).
  - El código del profesor **no trae un mecanismo de reversión**. Su gate del CD (scripts/gate_champion.py) **detiene** un despliegue malo, pero no revierte.
- **Conclusión:**
  - **Demostrar la reversión con un DAG es obligatorio** (rúbrica + §4.4); no es propuesta propia y no basta con tests.
  - Lo que es nuestro (libertad, porque el profesor no fija el mecanismo):
    - devolver el alias `@champion` a la versión guardada en `@champion_anterior`;
    - reaprobar v7 después del simulacro.
- **Nota técnica:** la herramienta Grep respeta .gitignore y no veía docs/ ni los docx. Se buscó con grep sobre el texto extraído de los docx y del pdf.

### 2026-12-04 03:20 (Lima) — Revisión de los puntos extra (sin cambios de código)

- El usuario notó que los extras no estaban planificados. **Es correcto.** En el plan del 2026-12-02 se descartó el runner autohospedado porque el repo es público, y la meta era cumplir lo obligatorio.
- **Precisión:** el enunciado (§4.4) acepta "un runner autohospedado de GitHub Actions **u otra herramienta de CI/CD local**". Sin runner se puede apuntar al extra.
- **Niveles del extra (tabla §4.4):**
  - +1: CI local. Un push a main dispara pruebas con datos reales y validación de DAG.
  - +2: además, CD. Se despliegan solos los DAG y la imagen nueva.
  - +3: además, CT con gatillo, comparación y aprobación humana. Esto ya existe en las fases 4–6.
- **Condiciones de los extras:** se demuestran en vivo en la sustentación; máximo 5 extras; un extra que no se explica vale 0.
- **Otro extra (rúbrica):** +1 por políticas de aceptación (métricas y umbrales, backtest, convivencia o modo sombra, criterio de negocio). Solo falta convivencia o modo sombra.
- **Pendiente:** decisión del usuario. El usuario pidió mostrar siempre la tabla de avance (fases 0–9 + extras).

### 2026-12-04 03:20 (Lima) — FASE 6 cerrada: demostración real con DAG (aprobar → revertir → reaprobar)

- **Aprobación del usuario:**
  - "ok seguimos". Responsable: **Gustavo Abarca Valdiviezo**.
  - Extras: se incluyen en el plan después de la fase 8.
- **Fuentes:**
  - enunciado §4.4 ("quién aprueba… y cómo se revierte… se demuestra con los DAG del proyecto");
  - rúbrica ("demostrado (automático, manual, aprobación y reversión)");
  - PDF S14 ("quién aprueba el paso a producción, con qué evidencia y cómo se revierte").
- **Propuesta propia:** reversión con `@champion_anterior` y reaprobación final de v7.
- **Secuencia** (todo con el DAG `aprobacion_challenger`, salvo el paso 2):

  | # | Acción | Run de Airflow | Resultado | Run MLflow |
  |---|---|---|---|---|
  | 1 | aprobar v7 | `demo_aprobar_v7` | `@champion` = v7, `@champion_anterior` = v1, sin pendiente | 65585d76 |
  | 2 | inferencia p12 | `demo_inferencia_p12_v7` (DAG `inferencia_venta_financiera`) | 241 600 clientes puntuados con v7 (xgb); el monitoreo se disparó solo y terminó bien | inferencia 3c0af48a |
  | 3 | revertir | `demo_revertir_v7` | `@champion` = v1 en un paso, sin reentrenar; v7 queda con decision = revertido | 54f8907b |
  | 4 | reaprobar v7 | `demo_reaprobar_v7` | `@champion` = v7 (decision = aprobado, responsable = Gustavo Abarca Valdiviezo), `@champion_anterior` = v1 | 128baad3 |

- **Monitoreo p12 con v7:**
  - el gatillo **no** se dispara, y es lo correcto: "el gatillo de este champion cuenta solo sus propios meses", y p11 lo puntuó v1;
  - nivel 1: `grp_campecs06m` con PSI 0.21, en ámbar.
- **Historial:** `historial_champion.json` conserva también la demo antigua v3 (02:37–02:39, contra la política). Esa demo quedó **superada** por la corrección de la fase 6. No se borra: es trazabilidad.
- **Estado final:** `@champion` = v7 (xgb), `@champion_anterior` = v1 (lda), sin `@challenger`.

### 2026-12-04 03:30 (Lima) — Commit local `2c284e1` (D8 + ciclo CD demostrado)

- Aprobado por el usuario ("SI").
- Archivos: `src/evaluation.py`, `src/training.py`, `docs/decisiones_diseno.md`, `.gitignore`, `BITACORA.md`.
- No se incluyó `data/`: qué reportes agregados se versionan se decide en la fase 7. El historial lleva el nombre del responsable.
- Sin push: `main` está 9 commits por delante de `origin/main`.
- Esta entrada queda sin commit hasta el siguiente.

### 2026-12-04 03:45 (Lima) — Push al final + plan de la fase 7 (sin cambios de código)

- **Decisión del usuario:** "TODAVÍA NO HAGAS PUSH, LO HAREMOS AL FINAL DE TODO".
- **Fuentes revisadas para el tablero:**
  - enunciado §4.5 y su rúbrica (2.5 pts: "por niveles, con acciones, analítica preventiva y un análisis que explica su objetivo; sin análisis o sin sustentación vale 0");
  - notas del tablero S13 (`docs/TABLERO/Nuevo Documento de texto.txt`) y el HTML del tablero (Chart.js 4.4.1, pestañas por nivel);
  - clase 13 (dashboard = storytelling visual: inicio, nudo y desenlace; umbral y acción por nivel; "si un tablero no tiene un accionable, no sirve");
  - clase 14 (GitHub Pages publica el resultado de los tableros);
  - `reporte_pages.py` y `plantilla_pages.html` del profesor (plantilla HTML + JSON inyectado);
  - Manual de GitHub Actions y Pages (job `publicar` con `upload-pages-artifact` / `deploy-pages`);
  - enunciado §7 (carpeta `reports/` para el tablero).
- **Datos disponibles:** `historico_mon_lvl_1.csv` (p7–p12) y `historico_mon_lvl_2.csv` (p7–p11), diagnóstico y gatillo por mes, `comparacion_v2..v7.json`, `historial_champion.json`. Todo son agregados.
- **Pendiente:** aprobación del plan y decidir si el nombre del responsable aparece en el tablero público.

### 2026-12-04 03:55 (Lima) — FASE 7: tablero implementado (sin commit)

- **Aprobación del usuario:** "OK" al plan. No eligió entre (a) y (b) para el nombre, así que se aplica **(b), solo el rol** ("Responsable del modelo"). Es configurable: `tablero.mostrar_nombre_responsable` en config.yaml. Se verificó que `reports/index.html` no contiene el nombre ni identificadores de clientes.
- **Archivos:**
  1. `src/tablero.py` (nuevo). Lee los históricos de nivel 1 y 2, diagnósticos, gatillos, comparaciones, historial del CD y aliases del Registry. Arma un JSON de agregados, lo inyecta en la plantilla y escribe `reports/index.html`. Es el patrón de `reporte_pages.py` del profesor. Uso manual: `python -m src.tablero`.
  2. `reports/plantilla_tablero.html` (nuevo). Pestañas: Inicio (storytelling inicio/nudo/desenlace, clase 13), Resumen, 1 Control de ejecución, 2 Performance, 3 Negocio, 4 Operativo, 5 Champion/Challenger, Analítica y Datos (contrato de datos), igual que el tablero S13. Cada indicador lleva pregunta, valor, estado (ícono + texto) y acción del runbook. Hay selector de partición y enlace directo con `#pestaña`.
  3. `reports/assets/chart.umd.js`: Chart.js 4.4.1 (MIT), la misma versión del tablero del profesor. Va en el repo para que funcione sin internet.
  4. `dags/monitoring_dag.py`: tarea `generar_tablero` después de `evaluar_gatillo`, en paralelo con `hay_gatillo`.
  5. `dags/approval_dag.py`: tarea `generar_tablero` después de `ejecutar_accion`.
  6. `config/config.yaml`: bloque `tablero` (salida, plantilla, `airflow_url` del botón, responsable público).
- **Rigor:** las tendencias preventivas usan solo meses del mismo modelo (no mezclan v1 con v7). La demo antigua de v3 aparece tachada como "superada". El runbook se agrupa por indicador.
- **Prueba en el pipeline:** run `tablero_p12_prueba` de `monitoreo_venta_financiera`. Las 11 tareas salieron bien; `disparar_challenger` quedó en skipped, como corresponde, y `generar_tablero` en success. `DagBag` sin errores. JavaScript validado con `node --check`. Se revisaron capturas de Edge headless de todas las pestañas.
- **Paleta:** la de referencia de la guía de visualización, validada con el script (6 series, claro y oscuro: PASS). El aviso de contraste se cubre con tablas de datos.
- **Hallazgo:** al reprocesar un mes, `gatillo_pN.json` se sobrescribe. Por eso p12 muestra el gatillo de v7, y el que disparó v7 con v1 quedó en MLflow (tags del run de monitoreo) y en `comparacion_v7.json`. El tablero muestra la columna "Gatillo de" en las comparaciones.
- **Pendiente menor (CORREGIDO 2026-12-04 04:00, OK del usuario):** el comentario de `metrica_negocio` en config.yaml decía "desempate cuando ... mismo avg_decay_pct". Desde D8 el desempate es "mismo avg_auc_backtest". Es solo un comentario; se corrige con OK.
- **Publicación:** en la fase 8 (job de Pages del CI) y se ve en línea con el push final.

### 2026-12-04 04:05 (Lima) — Commit local de la fase 7

- **Usuario:** "1 si, 2 solo el rol". El tablero muestra "Responsable del modelo"; el nombre queda solo en MLflow (`tablero.mostrar_nombre_responsable: false`).
- **Commit:** `src/tablero.py`, `reports/` (plantilla, index.html, assets/chart.umd.js), `dags/monitoring_dag.py`, `dags/approval_dag.py`, `config/config.yaml` (bloque tablero + comentario de metrica_negocio) y `BITACORA.md`.
- No se incluyó `data/`.
- Sin push.

### 2026-12-04 04:30 (Lima) — FASE 8: CI implementado y probado en local (sin commit)

- **Aprobación del usuario:** "ok" al plan.
- **Fuentes:** `ci.yml`, `requirements-ci.txt` y `tests/validar_dags.py` del repo del profesor; Manual de GitHub Actions y Pages (job `publicar`); enunciado §4.4 y clase 13 (límites del runner).
- **Archivos nuevos:**
  - `.github/workflows/ci.yml` con tres jobs: `pruebas` (pytest), `imagen` (docker build + DAG) y `publicar` (Pages con `reports/`, solo en main).
  - `requirements-ci.txt`: numpy, pandas, scipy, scikit-learn, joblib, PyYAML y pytest, con las versiones de requirements.txt.
  - `tests/conftest.py` y `tests/validar_dags.py` (además exige los 4 DAG esperados).
  - `tests/test_config.py` (7 pruebas), `tests/test_monitoreo.py` (10: PSI, semáforo, 4 casos del diagnóstico, reglas 1/2/3 del gatillo y "solo meses del mismo champion"), `tests/test_evaluation.py` (7: GetBestModel D8), `tests/test_challenger.py` (7: aprobar/rechazar/revertir/reaprobar con Registry simulado) y `tests/test_tablero.py` (2: niveles, acciones, solo agregados, sin nombre del responsable).
- **Prueba local equivalente al CI:**
  - `pruebas`: contenedor limpio `python:3.11-slim` solo con requirements-ci → **32 passed**.
  - `imagen`: `docker build` → validar_dags carga los 4 DAG sin errores.
- **Ajuste durante la prueba:** el test de desempate por GEC suponía que un modelo de ruido tiene menor GEC. Es falso: la GEC premia el recall y el umbral F1-máximo de un modelo de ruido captura a casi todos. El test se reescribió para fijar la GEC y probar la **regla** (empate de AUC → mayor GEC; sin empate manda el AUC). No se cambió código del modelo.
- **Se activa con el push final:** el CI corre en GitHub y Pages se activa una vez con `gh api repos/<usuario>/<repo>/pages -f build_type=workflow` (paso 8 del manual), con OK del usuario.

### 2026-12-04 04:35 (Lima) — Commit local de la fase 8

- **Usuario:** "si".
- **Commit:** `.github/workflows/ci.yml`, `requirements-ci.txt`, `tests/` (7 archivos) y `BITACORA.md`.
- Sin push.

### 2026-12-04 05:15 (Lima) — FASE 9: documentación y storytelling (sin commit)

- `docs/decisiones_diseno.md`: D20–D24 con evidencia y cifras, más la sección "Actualizaciones del Proyecto Final" (esquema temporal, D6 aliases, D8, D10 isotónica, D11 DAG propio, D12 0.10/0.25).
- `docs/cd_ct.md` (nuevo): dónde corre cada parte, flujo, pasos automáticos/semiautomáticos/manuales, quién aprueba, cómo se revierte y el ciclo demostrado con los run de Airflow.
- `README.md` nuevo para el Proyecto Final. El README y el ARRANQUE de la P2/P3 pasan a `docs/historial/` con `git mv`.
- Tablero: arreglado el salto de scroll al abrir con `#pestaña`; se regeneró `reports/index.html`.
- `docs/storytelling.pdf` (10 láminas, inicio → nudo → desenlace), impreso con Edge desde `docs/storytelling_fuente/storytelling.html`, que usa las capturas del tablero en modo claro.
  - Cifras verificadas contra `comparacion_v*.json`, `historico_mon_lvl_2.csv`, la tabla de evidencia de D8 y la tasa de compra calculada de `pN_extrac.csv` (p8 4.80 %, p10 2.53 %).
  - Se corrigió una frase: xgb superó en AUC de backtest al modelo elegido en las 4 ventanas, no "fue el mejor de todos".
- Sin commit ni push.

### 2026-12-04 05:20 (Lima) — Commit local de la fase 9

- **Usuario:** "1 si 2 no". Se hace el commit y el PDF no lleva el nombre del usuario.
- **Commit:** `docs/decisiones_diseno.md`, `docs/cd_ct.md`, `README.md`, `docs/historial/`, `docs/storytelling.pdf`, `docs/storytelling_fuente/storytelling.html` + `tablero_inicio.png`, `reports/` y `BITACORA.md`.
- Sin push.

### 2026-12-04 05:20 (Lima) — Prueba en clon limpio (`MLOPS\FINAL-TEST`, proyecto Docker `final-test`)

- Clon del repo local (commit `2ae3103`), sin `mlflow.db`, sin modelos y sin salidas. El usuario copió los datos para no esperar la descarga.
- Se detuvo el proyecto original (sin borrar nada) para liberar los puertos 8080 y 5000.
- Resultados:
  - `docker compose up -d --build` ✅
  - `airflow-init` (admin/admin) ✅
  - 4 DAG sin errores de importación ✅
- Entrenamiento desde cero ✅: 11 min, 9 tareas en verde, `@champion` = v1 **xgb**. Es coherente con D8 actualizada; el lda del original se eligió con el criterio anterior.
- Inferencia p7 → monitoreo automático → tablero ✅.
- Inferencia p8 → nivel 2 de p7 ✅. Diagnóstico "Todo en orden": Gini 66.7, O/E 0.94. La dimensión performance sale en rojo por la relación variable-target de una variable, que es complementaria y no entra en el diagnóstico (`config.yaml` `diagnostico.performance`).
- **Descarga desde Drive** ✅: se borró `p9_extrac.csv` del clon y la inferencia de p9 lo bajó solo, con el mismo tamaño que el original.
- Seguridad: git ignora `scores_clientes.csv`, `scores_p6.csv` y `referencia.pkl`.
- Hallazgos:
  - modelos `.pkl` de la P2/Parcial ya versionados (el README dice lo contrario);
  - filas de PSI que parecen duplicadas en el tablero (son crudo y preprocesado).
- El clon quedó detenido, sin borrar. El original se volvió a levantar: `@champion` = v7, `@champion_anterior` = v1.

### 2026-12-04 05:40 (Lima) — Arreglos tras el clon limpio (sin commit)

- **Usuario:** "1 arreglalo / 2 si": se aplican los 3 arreglos y el clon `FINAL-TEST` se conserva para probar Jenkins.
- `README.md`:
  - orden de ejecución: el entrenamiento tarda unos 11 min y una corrida desde cero elige xgb como v1 (D8 actualizada);
  - seguridad: los `.pkl` de la P2/Parcial ya versionados quedan como historial; no se suben modelos nuevos.
- `docs/cd_ct.md`: nota al inicio del ciclo demostrado (v1 = lda por el criterio anterior; una corrida nueva da xgb).
- `reports/plantilla_tablero.html`:
  - la tabla de alertas distingue el PSI "(crudo)" del "(preprocesado)";
  - el diagnóstico cruzado usa `d.modelo` cuando falta `modelo_medido`. Los diagnósticos de p9–p11 son anteriores a ese campo, por eso aparecía "v".
- Tablero regenerado. 32 pruebas en verde en `python:3.11-slim`.

### 2026-12-04 06:00 (Lima) — Commit `2cbdb45` + guía de estudio interactiva

- **Usuario:** "si". Commit local `2cbdb45` con los arreglos del clon limpio.
- Guía de estudio **fuera del repo**: `MLOPS\FINAL\GUIA_ESTUDIO\guia_proyecto.html`. Es un HTML sin conexión, organizado según la rúbrica del §9 (13 temas). Cada tema trae:
  - la cita del profesor;
  - qué hicimos;
  - "¿por qué?" desplegable;
  - números;
  - preguntas probables;
  - un mini test.

  Incluye un simulador con 32 preguntas y marca qué es propuesta propia.
- No se publica ni se sube. Sin push.

### 2026-12-04 06:30 (Lima) — Guía de estudio: fondo oscuro + versión Markdown con gráficos

- La guía HTML tiene un botón de fondo oscuro, que se recuerda en el navegador.
- Por pedido del usuario: `GUIA_ESTUDIO/guia_proyecto.md`, con todo el contenido de la guía HTML. Lleva 12 gráficos y diagramas PNG en `GUIA_ESTUDIO/img/`:
  - rúbrica, esquema temporal, flujo de los DAG y niveles con rezago;
  - Gini y O/E de v1;
  - matriz del diagnóstico, challengers y D8;
  - ciclo de CD, tasa de compra y CI.

  Los gráficos usan las cifras verificadas y la paleta del tablero. Siguiente: convertir el Markdown a Word.
- Todo **fuera del repo**. Sin commit ni push.


### 2026-12-05 05:20 (Lima) — Frases 4 y 5 de estudio más precisas

- **Usuario:** "si". En la guía (HTML y Markdown) y en `sesion_hoy.html`:
  - frase 4: ahora nombra las dos reglas del gatillo (D20) y los tres criterios de aceptación más la aprobación manual (D21);
  - frase 5: aclara que fueron seis challengers (v2–v7): cinco perdieron y v7 ganó.
- Archivos fuera del repo. Sin commit ni push.

### 2026-12-05 (Lima) — Frase 5 de estudio precisada

- **Usuario:** "si". La frase 5 (guía HTML, Markdown y `sesion_hoy.html`) aclara que cambió la regla con que el AutoML **elige** el candidato (D8), no la política para ganar al champion (D21).
- Archivos fuera del repo. Sin commit ni push.

### 2026-12-05 05:50 (Lima) — Tema 13 en la guía: cómo abrir y mostrar el proyecto

- **Usuario:** "listo". Stack original levantado (`docker compose up -d`). Capturas de Airflow, MLflow y las 9 pestañas del tablero, sin ejecutar DAGs ni cambiar el champion.
- Tema 13 nuevo en `GUIA_ESTUDIO/guia_proyecto.html` y `.md`; imágenes en `GUIA_ESTUDIO/img/p_*.png` (fuera del repo).
- En el navegador temporal de las capturas se activó "New model registry UI" de MLflow (solo preferencia de ese navegador).

### 2026-12-05 10:50 (Lima) — Audio de repaso para el avance (14:00)

- **Usuario:** pidió un audio tipo historia con preguntas para escuchar en el carro. Generado en local con la voz "Microsoft Sabina" (es-MX): `GUIA_ESTUDIO/audio/1_la_historia.wav`, `2_preguntas.wav`, `3_flujo_y_pantallas.wav` (17 min en total) y sus guiones `.txt`. Fuera del repo; sin commit ni push.
- Ensayo hecho: tablero completo, preguntas, 4 DAG y MLflow. El avance es a las **14:00** (no a las 10:00).
- **Por corregir antes del 12** (con aprobación): D20 dice que la regla 3 bloqueó en p11 y p12, pero el tablero actual muestra p11 disparado y p12 sin evaluar; la descripción de `automl_venta_financiera` dice "8 tareas" y son 9.

### 2026-12-05 11:05 (Lima) — Correcciones de texto (sin commit)

- **Usuario:** "HAZLA".
- `docs/decisiones_diseno.md` D20: la evidencia de la regla 3 ya no dice "p11 y p12 bloqueados" (eso fue en una corrida anterior). Ahora remite a la bitácora y a `tests/test_monitoreo.py`, y describe el estado actual del tablero: p10 y p11 disparados (v2, v3), gatillo de p12 con v1 (v4–v7), p12 sin evaluar con v7.
- D3: nota de actualización: novena tarea `comparar_challenger`.
- `dags/automl_dag.py`: descripción "9 tareas" (antes "P3: 8 tareas"). Sintaxis verificada.
- Sin commit ni push: van con el push posterior al avance.

### 2026-12-05 11:20 (Lima) — Commit 14 y push a main (antes del avance)

- **Usuario:** "REALIZALO ENTONCES Y LO RECOMENDADO" (opción 1: se sube `historial_champion.json` con el nombre del responsable; el nombre ya figura como autor de los commits).
- Commit con las correcciones de D20/D3, la descripción del DAG y la evidencia agregada: `data/monitoring/` y los resúmenes de `data/output/inference/` (sin scores por cliente). No se suben `docs/storytelling_fuente/tablero_cdct.png` ni `tablero_control.png` (no se usan).
- Push de los 14 commits a `main`. Siguiente: CI en verde y activar GitHub Pages (Settings → Pages → Source: GitHub Actions).

### 2026-12-05 11:25 (Lima) — Push hecho; hallazgo: el repo responde 404 sin sesión

- Push `0d48f07..b9c0c55` a `main` (14 commits). `main` igual a `origin/main`.
- La API y la web de GitHub responden **404 sin sesión**: el repo parece **privado** (antes se asumía público). Hay que confirmarlo en Settings. Si es privado: el profesor necesita acceso para clonar, y GitHub Pages en un repo privado exige un plan de pago. No se puede ver el CI sin sesión: el usuario lo revisa en la pestaña Actions.

### 2026-12-05 11:40 (Lima) — CI: `publicar` se salta con el repo privado

- El usuario confirmó que el repo es **privado** y que el profesor tiene acceso. Lo piden la P2 y la P3: "privado y con acceso de colaborador para la cuenta docente". El Manual S13 dice que Pages es gratuito solo en repos públicos, pero era para el repo de ejercicio `demo-actions-…`.
- Run #1 de `main` (`b9c0c55`): `pruebas` ✅, `imagen` ✅, `publicar` ❌ (Pages no está disponible en un repo privado).
- **Usuario:** "CORRIGELO". En `ci.yml`, `publicar` corre solo si `github.event.repository.private == false`. README: el tablero se entrega en `reports/index.html`.
- **Pendiente tras el avance:** preguntar al profesor si le basta `reports/index.html`. Luego ajustar las menciones a Pages en el storytelling, `cd_ct.md`, D23, `config.yaml` y el texto del tablero.
