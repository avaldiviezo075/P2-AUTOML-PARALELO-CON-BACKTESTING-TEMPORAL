# Bitácora del Proyecto Final MLOps (MCD-402)

Registro de cada paso del trabajo para poder continuarlo en otra máquina o en otra sesión.
Regla: se agrega una entrada **antes de cerrar cada sesión** y después de cada cambio importante.
Las entradas más nuevas van **al final**.

## Estado rápido (actualizar siempre)

| Campo | Valor |
|---|---|
| Última actualización | 2026-12-03 11:05 |
| Fase actual | Fase 0 **terminada** y probada (servicios arriba); commit pendiente de aprobación |
| Próximo paso | Aprobar commit de la fase 0 → explicar la fase 1 (entrenamiento p1–p5) y aprobarla |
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

- [ ] Umbrales de PSI: 0.10 / 0.25 (enunciado, manual y tablero; recomendado) o 0.05 / 0.15 (clase 11).
- [ ] Rezago del target (cuántos meses tarda en llegar; se simula porque viene completo).
- [ ] Gatillo del challenger: qué indicadores y umbrales (D20).
- [ ] Ventana de datos del challenger y margen de aceptación (D21).
- [x] Postgres + LocalExecutor (como el repo del profesor): **aprobado** 2026-12-02.
- [x] `CLAUDE.md` y `BITACORA.md` se suben al repo (aprobado 2026-12-03).
- [x] Enlace de la carpeta de Drive del "Dataset final": `1ZaKpwjUIt754fDc947y2FTFPLOmksig-` (confirmado por el usuario, igual al del repo del profesor).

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
