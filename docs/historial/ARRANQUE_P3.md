# Guía de Arranque — AutoML Venta Financiera (P3)

## Requisitos previos

- Docker Desktop instalado y corriendo
- Git instalado
- Los archivos CSV en `data/input/` (p1_extrac.csv ... p10_extrac.csv)

---

## 1. Clonar / posicionarse en el proyecto

```powershell
cd "G:\GABARCA\2026\MAESTRIA-2026-ULTIMO-CICLO\ULTIMO CICLO SI O SI\MLOPS\PARCIAL\MLOPS-PARCIAL"
```

---

## 2. Levantar el sistema completo

```powershell
docker-compose up --build
```

Primera vez: tarda 5-10 minutos (instala dependencias).
Esperar hasta ver en los logs:

```
airflow_webserver  | [INFO] Listening at: http://0.0.0.0:8080
mlflow_server      | [INFO] Listening at: http://0.0.0.0:5000
```

---

## 3. Abrir las interfaces

| Servicio | URL | Usuario | Contraseña |
|---|---|---|---|
| Airflow UI | http://localhost:8080 | admin | admin |
| MLflow UI  | http://localhost:5000 | — | — |

---

## 4. Ejecutar el pipeline

En la UI de Airflow:

1. Buscar el DAG `automl_venta_financiera`
2. Activar el toggle (columna izquierda)
3. Click en **▶ Trigger DAG**
4. Click en la corrida activa para ver el progreso tarea por tarea

El pipeline ejecuta 8 tareas en orden:

```
validar_datos → preprocesar → optimizar_hiperparametros → entrenar_modelos → backtesting → seleccionar_campeon → registrar_experimentos → generar_reporte
```

---

## 5. Ver resultados

**Artefactos locales** (modelos + metadata JSON):
```
data/output/<dag_run_id>/
    *_model.pkl
    *_metadata.json
    backtesting_results.json
    results_summary.json
```

**Experimentos en MLflow:**
Abrir http://localhost:5000 → experimento `AutoML_VentaFinanciera`
Cada modelo tiene su propio run con métricas, parámetros y artefactos.

**Modelo campeón en Model Registry:**
http://localhost:5000 → pestaña "Models" → etapa `Production`

---

## 6. Ver logs en tiempo real

En otra terminal:

```powershell
# Tareas del DAG
docker logs -f airflow_scheduler

# Servidor MLflow
docker logs -f mlflow_server
```

---

## 7. Detener el sistema

```powershell
docker-compose down
```

Para detener y eliminar volúmenes (reset completo):

```powershell
docker-compose down -v
```

---

## Comandos útiles de diagnóstico

```powershell
# Verificar que los contenedores están corriendo
docker ps

# Listar DAGs disponibles
docker exec airflow_scheduler airflow dags list

# Probar que el DAG no tiene errores de sintaxis
docker exec airflow_scheduler python /app/dags/automl_dag.py

# Ver estado de la última corrida
docker exec airflow_scheduler airflow dags state automl_venta_financiera <dag_run_id>

# Reconstruir imagen sin caché (tras cambios en requirements.txt)
docker-compose build --no-cache
docker-compose up
```

---

## Estructura de servicios Docker

```
docker-compose.yml
├── mlflow          → servidor de tracking (puerto 5000)
├── airflow-init    → inicializa BD y usuario admin (corre una sola vez)
├── airflow-webserver → UI web (puerto 8080)
└── airflow-scheduler → ejecuta las tareas del DAG
```

Todos los servicios montan el proyecto como volumen (`- .:/app`),
por lo que cambios en `src/` o `dags/` se reflejan sin reconstruir la imagen.

---

## Configuración del pipeline

Todos los parámetros están en `config/config.yaml`:

| Parámetro | Valor actual | Descripción |
|---|---|---|
| `sample_fraction` | 0.10 | Usa el 10% de los datos (288k filas) |
| `parallel` | false | Cambiar a `true` para entrenamiento paralelo |
| `hpo.n_iter` | 20 | Trials de Optuna por modelo |
| `mlflow.tracking_uri` | http://mlflow:5000 | URI del servidor MLflow dentro de Docker |
| `metrica_negocio.valor_cliente` | 500 | Ingreso por cliente convertido |
| `metrica_negocio.costo_contacto` | 50 | Costo por contacto fallido |
