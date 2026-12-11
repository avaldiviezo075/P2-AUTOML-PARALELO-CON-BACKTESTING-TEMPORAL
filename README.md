# Pipeline MLOps de punta a punta — Propensión a venta financiera

Proyecto Final del curso MCD-402 Machine Learning Operations (URP). Grupo de 1 integrante, así que
cubre el **modelo 1: propensión** (`target`): a quién ofrecer el préstamo de efectivo.

El sistema entrena el modelo con AutoML, lo registra en MLflow con aliases y puntúa cada mes. Además:

- monitorea el data drift y el concept drift;
- reentrena un **challenger** cuando la política de gatillo lo pide;
- lo compara con el **champion** y deja la aprobación del reemplazo a una persona responsable, que
  también puede revertir;
- publica un tablero con acciones.

Todo corre con `docker compose`. GitHub queda como repositorio, CI y publicación del tablero.

| | |
|---|---|
| Tablero | `reports/index.html` (se abre en el navegador, sin Docker). El repo es público, así que el CI también lo publica en GitHub Pages (solo agregados, nada por cliente) |
| Decisiones de diseño | [`docs/decisiones_diseno.md`](docs/decisiones_diseno.md) (D1–D14 y sus actualizaciones; D20–D24 del Proyecto Final) |
| CD/CT | [`docs/cd_ct.md`](docs/cd_ct.md) |
| CI/CD/CT local con Jenkins (extra) | [`docs/ci_cd_ct_local.md`](docs/ci_cd_ct_local.md) |
| Storytelling | [`docs/storytelling.pdf`](docs/storytelling.pdf) |

## Arquitectura

```
automl_venta_financiera        AutoML (Optuna, 9 algoritmos, backtesting en p6) → @champion
        │
inferencia_venta_financiera    puntúa pN con @champion ──dispara sin esperar──►
        │
monitoreo_venta_financiera     nivel 1 (pN, sin target) + nivel 2 (p(N-1), con target)
        │                      → diagnóstico cruzado → gatillo (D20) → tablero (reports/)
        │ gatillo
        ▼
automl_venta_financiera        modo challenger: ventana corrida → comparación en el mes que
 (modo challenger)             ninguno vio (D21) → @challenger si gana
        │
aprobacion_challenger          aprobar / rechazar / revertir (persona responsable) → tablero
```

- **Servicios:** Postgres (metadatos de Airflow, LocalExecutor), Airflow 2.10.5 (webserver y
  scheduler) y MLflow 2.22.0 (tracking y Model Registry), con una sola imagen `automl-mcd402:latest`.
  Sin GPU.
- **Esquema temporal:** entrenamiento con **p1–p5**, **p6** como referencia fuera de tiempo
  (backtest) y **p7 en adelante** como producción. El target llega con **1 mes de
  rezago**.
- **Model Registry:** `propension_venta_financiera` con los aliases `@champion`, `@challenger` y
  `@champion_anterior` (este último para revertir).

## Requisitos

- Docker Desktop (16 GB de RAM recomendados). No se necesita GPU.
- Conexión a internet la primera vez: los datos (`pN_extrac.csv`) se descargan solos de la carpeta
  de Drive del curso (`drive_folder` en `config/config.yaml`) y quedan en `data/input/`. **Los datos
  no están en el repositorio.**

## Arranque

```bash
git clone https://github.com/avaldiviezo075/P2-AUTOML-PARALELO-CON-BACKTESTING-TEMPORAL.git
cd P2-AUTOML-PARALELO-CON-BACKTESTING-TEMPORAL
docker compose up -d --build
```

La primera vez construye la imagen. `airflow-init` migra la base y crea el usuario.

| Servicio | URL | Usuario |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5000 | — |

## Orden de ejecución

En Airflow, activar los DAG y dispararlos en este orden. La configuración JSON se pega en el
formulario `http://localhost:8080/dags/<dag_id>/trigger` (caja **Configuration JSON**); en Airflow
2.10 el botón ▶ de la lista dispara sin formulario.

1. **`automl_venta_financiera`**, sin configuración: entrena con p1–p5, hace backtesting en p6,
   elige el campeón (GetBestModel, D8) entre 9 modelos de árboles y boosting y lo registra como
   `@champion`. Tarda entre 12 y 17 minutos según la máquina. Una corrida desde cero elige **xgb** como v1. Ver D8 en
   `docs/decisiones_diseno.md`.
2. **`inferencia_venta_financiera`** con `{"mes": "p7"}`. Repetir **en orden** para p8, p9... Cada
   mes dispara solo el monitoreo y este regenera el tablero. El orden importa: la migración entre
   buckets compara con el mes anterior, y el nivel 2 mide el mes anterior cuando llega su target.
3. **Gatillo:** si el monitoreo confirma concept drift (D20), dispara solo
   `automl_venta_financiera` en modo challenger, que compara y decide por política (D21).
4. **`aprobacion_challenger`**: si un challenger ganó, la persona responsable lo aprueba, lo rechaza
   o revierte el champion (ver [`docs/cd_ct.md`](docs/cd_ct.md)):

   ```json
   {"accion": "aprobar", "version": "<N>", "responsable": "<nombre>", "motivo": "<evidencia>"}
   ```

Desde la consola, el equivalente es:

```bash
docker compose exec airflow-scheduler airflow dags trigger inferencia_venta_financiera --conf '{"mes":"p7"}'
```

**Validar con meses no vistos, sin cambiar código:** dejar `pN_extrac.csv` en `data/input/` (o en la
carpeta de Drive del curso) y disparar la inferencia con `{"mes": "pN"}`, después del último mes
procesado.

**Regenerar el tablero a mano:** `docker compose exec -w /app airflow-scheduler python -m src.tablero`.

## Políticas en `config/config.yaml`

Cambiar una política no requiere cambiar código (enunciado 4.1).

| Bloque | Qué define |
|---|---|
| `monitoreo` (umbrales) | PSI 0.10 / 0.25, migración 3 / 6 pp, caída de Gini 2 / 5 pts, O/E verde [0.9, 1.1], orden de grupos 93 / 80 %, etc. (enunciado 4.3) y la acción de cada alerta (`acciones`) |
| `monitoreo.gatillo` | Concept drift en 2 meses medidos seguidos, o caída de Gini ≥ 5 pts; un challenger a la vez (D20) |
| `monitoreo.challenger` | Ventana de 5 + 1 meses; aceptación: Gini +1 pt, O/E en verde, ganancia top 20 % no peor; `modo_aprobacion: manual` (D21) |
| `monitoreo.rezago_target_meses` | Rezago del target: 1 mes (D22) |
| `tablero` | Salida, URL de Airflow para el botón de aprobación y rol público del responsable |

## CI (GitHub Actions)

[`.github/workflows/ci.yml`](.github/workflows/ci.yml), en cada push o pull request a `main`:

1. **pruebas:** pytest (37 pruebas en `tests/`) con `requirements-ci.txt`, sin Airflow ni MLflow.
2. **imagen:** `docker build` y validación de que los 4 DAG cargan (`tests/validar_dags.py`).
3. **publicar:** solo en `main` y solo si el repo es público, publica `reports/` en GitHub Pages. Con el repo privado se salta.

El CI no entrena ni usa datos reales: el runner no tiene los datos, ni GPU, ni acceso a Airflow o
MLflow (D23). Para correr las pruebas en local:

```bash
pip install -r requirements-ci.txt && pytest -q tests
```

## Estructura

```
.github/workflows/ci.yml   CI: pruebas → imagen y DAG → GitHub Pages
config/config.yaml         parámetros y políticas (monitoreo, gatillo, challenger, tablero)
dags/                      automl (entrenamiento y challenger), inferencia, monitoreo, aprobación
src/                       preprocesamiento, AutoML, evaluación (GetBestModel), registry, inferencia,
                           drift, monitoreo, challenger, tablero, descarga de Drive
tests/                     pruebas del CI y validación de los DAG
reports/                   tablero generado por el pipeline (index.html) y su plantilla
docs/                      decisiones de diseño, CD/CT, storytelling e historial (README de la P2/P3)
data/                      datos y salidas locales (no se versionan los datos ni los scores por cliente)
```

## Datos y seguridad

- No se suben a GitHub: los datos (`data/input/`), los scores por cliente, las credenciales ni
  `.env`. Tampoco se suben modelos serializados nuevos (`*.pkl`): los modelos viven en MLflow. Los
  `.pkl` de las corridas de referencia de la P2 y del Parcial (`data/output/2026-10-*`, `manual__*`)
  ya estaban en el repo y quedan como historial. No contienen datos de clientes.
- El tablero publicado tiene solo agregados. El nombre de la persona responsable queda en MLflow, no
  en la página.
- No se usa runner autohospedado de GitHub: el repositorio es público (enunciado 4.4). El CI/CD/CT
  local (extra de la sección 4.4) usa Jenkins en la máquina del grupo, que solo lee `main` y nadie de
  afuera puede dispararlo: ver [`docs/ci_cd_ct_local.md`](docs/ci_cd_ct_local.md).

## Antecedentes

Este repositorio continúa la Práctica 2 (AutoML paralelo con backtesting), el Parcial (orquestación)
y la Práctica 3 (inferencia y monitoreo). El README y la guía de arranque de esas entregas están en
[`docs/historial/`](docs/historial/), y sus decisiones (D1–D14) en `docs/decisiones_diseno.md`, con
las actualizaciones del Proyecto Final.
