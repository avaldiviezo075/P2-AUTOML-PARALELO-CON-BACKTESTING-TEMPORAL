# CD/CT del modelo de propensión — champion / challenger

Documento pedido en la sección 4.4 del enunciado: cómo llega un champion nuevo a producción y cómo se
reentrena el modelo; qué dispara el entrenamiento continuo, qué pasos son automáticos, cuáles son
semiautomáticos o manuales, quién aprueba el reemplazo y en qué punto, y cómo se revierte.

Las políticas están en `config/config.yaml` (bloque `monitoreo`): cambiar una política no requiere
cambiar código (enunciado 4.1). Las justificaciones están en `docs/decisiones_diseno.md`: D20
(gatillo), D21 (reemplazo y aceptación), D22 (concept drift con rezago) y D23 (CI).

## Dónde corre cada parte

| Parte | Dónde | Por qué |
|---|---|---|
| CI: pruebas, imagen y validación de los DAG | GitHub Actions (`.github/workflows/ci.yml`) | Solo prueba código. El runner no tiene datos, GPU ni acceso a Airflow o MLflow (enunciado 4.4, clase 13) |
| CD/CT: entrenamiento, inferencia, monitoreo, gatillo, challenger, aprobación y reversión | Plataforma local: `docker compose` con Airflow + MLflow + Postgres | Aquí están los datos y el Model Registry |
| Publicación del tablero | GitHub Pages (job `publicar` del CI) | El tablero lo genera el pipeline (`reports/`) y solo tiene agregados |
| CI/CD/CT local (extra) | Jenkins en la máquina del grupo (`Jenkinsfile`, [`ci_cd_ct_local.md`](ci_cd_ct_local.md)) | Cada push a `main` corre el CI con datos reales y, si pasa, despliega en Airflow y procesa el mes siguiente (gatillo → challenger → aprobación humana) |

## Flujo mensual

```
inferencia_venta_financiera (pN, @champion)            [automático]
   └─ dispara sin esperar ─► monitoreo_venta_financiera  [automático]
        nivel 1 de pN · nivel 2 de p(N-1) · diagnóstico cruzado
        ├─ generar_tablero (reports/index.html)          [automático]
        └─ evaluar_gatillo (D20) ── ¿dispara? ── no ─► el champion sigue
                                       │ sí
                                       ▼
        automl_venta_financiera (modo challenger)        [automático: CT]
           ventana corrida p(C-6)..p(C-2), referencia p(C-1), mismo AutoML
           └─ comparar_challenger en pC (D21)
                ├─ pierde ─► se quita @challenger, el champion sigue, se libera el gatillo
                └─ gana ──► @challenger esperando aprobación
                               │
                               ▼
        aprobacion_challenger                            [manual: persona responsable]
           aprobar ─► @champion = challenger, el anterior pasa a @champion_anterior
           rechazar ─► se quita @challenger
           revertir ─► @champion vuelve a @champion_anterior (un paso, sin reentrenar)
           └─ generar_tablero                            [automático]
```

## Pasos automáticos, semiautomáticos y manuales

| Paso | Tipo | Qué lo dispara | Dónde queda trazado |
|---|---|---|---|
| Inferencia del mes con `@champion` | Automático (en producción, mensual: D9/D14; en la entrega se dispara con `{"mes": "pN"}`) | Llegada de la partición | Run MLflow `etapa=inferencia`, `data/output/inference/pN/` |
| Monitoreo nivel 1 y nivel 2 | Automático | Lo dispara la inferencia al terminar | `data/monitoring/pN/mon_lvl_1_pN.csv`, `mon_lvl_2_p(N-1).csv`, `diagnostico_pN.json`, run `etapa=monitoreo` |
| Evaluación del gatillo (D20) | Automático | Al final del monitoreo | `gatillo_pN.json`, tags `gatillo_*` del run de monitoreo |
| Entrenamiento del challenger (CT) | Automático | Gatillo disparado | Runs del AutoML; versión registrada con alias `@challenger` |
| Comparación y decisión por política (D21) | Automático | Al terminar el AutoML del challenger | `data/monitoring/challenger/comparacion_vN.json`, run `etapa=comparacion_challenger`, tags `comparacion` y `decision` en la versión |
| **Aprobación del reemplazo** | **Manual** (`modo_aprobacion: manual`) | La persona responsable dispara el DAG `aprobacion_challenger` | Run `etapa=cd_aprobacion`, `historial_champion.json`, tags `decision` y `responsable` |
| Rechazo de un challenger que ganó | Manual | La persona responsable | Ídem |
| **Reversión** | **Manual**, en un paso | La persona responsable | Ídem |
| Regeneración del tablero | Automático | Al final del monitoreo y de cada aprobación o reversión | `reports/index.html` |
| Validación de que una política se cumple | Semiautomático | El pipeline calcula la política y la persona responsable revisa la evidencia en el tablero o en MLflow antes de aprobar | Tablero, pestaña Champion / Challenger |

Con `modo_aprobacion: automatico` (opción declarada en `config.yaml`), el challenger que gana pasa a
`@champion` sin intervención. Se eligió **manual**: en una entidad financiera el paso a producción
se aprueba aunque el resto esté automatizado (PDF S14: "en sistemas regulados la aprobación manual
se mantiene"; clase 13: "igual alguien tiene que dar el doble check manual").

## Quién aprueba, con qué evidencia y en qué punto

- **Quién:** la persona responsable del modelo. Su nombre queda en MLflow (tag `responsable`) y en el
  historial del CD; el tablero público muestra solo el rol.
- **En qué punto:** después de que el challenger **ganó** la política de aceptación y antes de que
  puntúe un mes de producción. El DAG rechaza aprobar una versión que perdió o que no pasó por la
  comparación: el reemplazo es una política, y el humano da el doble check (PDF S14: "solo lo
  reemplaza si la supera").
- **Con qué evidencia:** `comparacion_vN.json` y el tablero (pestaña Champion / Challenger), con
  Gini, O/E y ganancia del 20 % superior de los dos modelos en el mismo mes que ninguno vio.

## Cómo se ejecuta

En Airflow, abrir http://localhost:8080/dags/aprobacion_challenger/trigger (el botón «Abrir el DAG
de aprobación» del tablero lleva ahí), pegar el JSON en la caja **Configuration JSON** y pulsar
**Trigger**. En Airflow 2.10 el botón ▶ de la lista de DAG dispara sin formulario, con la
configuración vacía, y `validar_solicitud` rechaza esa corrida. JSON de cada acción:

```json
{"accion": "aprobar",  "version": "7", "responsable": "<nombre>", "motivo": "<evidencia>"}
{"accion": "rechazar", "version": "7", "responsable": "<nombre>", "motivo": "<motivo>"}
{"accion": "revertir", "responsable": "<nombre>", "motivo": "<motivo>"}
```

Desde la consola:

```bash
docker compose exec airflow-scheduler airflow dags trigger aprobacion_challenger \
  --conf '{"accion":"revertir","responsable":"<nombre>","motivo":"<motivo>"}'
```

**Forzar el gatillo (reentrenamiento en vivo).** Se envía al DAG de entrenamiento la misma
configuración que manda el monitoreo cuando el gatillo se dispara, más el motivo en `demostracion`.
`mes_comparacion` es el mes medido (tiene que tener target) y `origen_gatillo`, el mes del monitoreo
(el siguiente). El challenger entrena con la ventana corrida (D21), se compara en `mes_comparacion`
y la política de `config.yaml` decide:

```bash
docker compose exec airflow-scheduler airflow dags trigger automl_venta_financiera \
  --conf '{"modo":"challenger","mes_comparacion":"p11","origen_gatillo":"p12","demostracion":"<motivo>"}'
```

## Cómo se revierte

`revertir` mueve `@champion` a la versión guardada en `@champion_anterior`, en un solo paso, **sin
reentrenar** (es como volver al entorno anterior en el patrón blue/green del PDF S14, y como el plan
de contingencia de la clase 11: "utilizar el del mes anterior"). La versión revertida queda con
`decision = revertido`. La inferencia siguiente carga el modelo por alias, así que el cambio aplica
al próximo mes sin tocar código.

## Ciclo demostrado (2026-12-08)

Corrida desde cero con el commit `d25bb6d`: el champion v1 es `xgb` (AUC en p6 0.8394, Gini 67.9).
Se procesaron p7–p12 en orden.

### 1. Con los datos, el gatillo no se disparó

| Mes medido | Gini | Caída frente al backtest | O/E | Diagnóstico |
|---|---|---|---|---|
| p7 | 66.7 | 1.2 | 0.97 | Todo en orden |
| p8 | 69.2 | −1.3 | **1.47** (rojo) | **Concept drift** |
| p9 | 69.8 | −2.0 | 1.05 | Todo en orden |
| p10 | 71.8 | −4.0 | 0.86 (ámbar) | Todo en orden |
| p11 | 71.9 | −4.0 | 0.89 (ámbar) | Todo en orden |

Hubo concept drift solo en p8. La política (D20) pide 2 meses medidos seguidos o una caída de Gini
de 5 puntos o más, y ninguna se cumplió (`data/monitoring/<mes>/gatillo_<mes>.json`).

### 2. Gatillo forzado y declarado (enunciado 4.1)

Enunciado 4.1: *"Si los datos no generan una alerta por sí solos, se puede forzar el gatillo
documentando cómo y por qué."*

- **Cómo:** se disparó `automl_venta_financiera` con la misma configuración que envía el DAG de
  monitoreo cuando el gatillo se dispara (`mes_comparacion` = mes medido, `origen_gatillo` = mes
  del monitoreo), más un campo `demostracion` con el motivo. La política de aceptación no cambió.
- **Por qué p8:** es el único mes con concept drift. No disparó porque fue un solo mes.
- **Por qué p11:** es el último mes con target. La elección del mes es **propuesta propia**: el
  enunciado no fija cuál.

| Run de Airflow | Challenger | Entrena / ref. | Compara en | Gini champion → challenger | O/E | Ganancia top 20 % champion → challenger | Resultado |
|---|---|---|---|---|---|---|---|
| `gatillo_forzado_p8` | v2 xgb | p2–p6 / p7 | p8 | 69.17 → 69.05 ✗ | 1.47 ✗ | 1 374 250 → 1 375 750 ✓ | pierde |
| `gatillo_forzado_p11` | v3 xgb | p5–p9 / p10 | p11 | 71.90 → 72.32 ✗ (umbral 72.90) | 0.83 ✗ | 19 550 → 22 050 ✓ | pierde |

Los dos se rechazaron por política: se quitó `@challenger`, la versión quedó con
`decision = rechazado_por_politica` y `@champion` siguió en v1. Así queda demostrado el ciclo
obligatorio del 4.1: gatillo, entrenamiento del challenger, comparación y decisión de rechazo.

### 3. Aprobación y reversión (demostración declarada)

Con la política real ningún challenger ganó. Para demostrar la aprobación y la reversión que pide la
rúbrica, la política se cambió **solo en `config.yaml`** y de forma declarada (enunciado 4.1:
*"cambiar una política no requiere cambiar código"*): `gini_margen_pts` 1.0 → 0.0 y `oe_en_verde`
true → false. La comparación guarda la política que usó.

| Paso | Run de Airflow | Resultado |
|---|---|---|
| Challenger con la política relajada | `demo_aprobacion_p11` | v4 xgb (mismos números que v3) **gana** → `@challenger` = v4 |
| Aprobación (persona responsable) | `manual__2026-12-08T19:19:57` | `@champion` = v4, `@champion_anterior` = v1 |
| Inferencia con el champion nuevo | `demo_p12_con_v4` | p12 puntuado con v4 sin cambiar código; el monitoreo se disparó solo |
| Reversión (persona responsable) | `manual__2026-12-08T19:25:40` | `@champion` = v1 en un paso, sin reentrenar; v4 queda `decision = revertido` |
| Política restaurada | — | `gini_margen_pts` 1.0 y `oe_en_verde` true (`config.yaml` igual al commit) |
| Inferencia con v1 otra vez | `reversion_p12_con_v1` | Reutiliza la carpeta original de p12 (corrida idempotente) |

Antes de la aprobación hubo una corrida con la configuración vacía (`manual__2026-12-08T19:17:09`):
`validar_solicitud` la rechazó y el registro no cambió. En el tablero, v2 y v3 llevan la etiqueta
«forzado» y v4 la etiqueta «demostración». El historial queda en
`data/monitoring/challenger/historial_champion.json` y en los runs `etapa=cd_aprobacion` de MLflow.

## Qué prueba el CI de este flujo

`tests/test_challenger.py` prueba, con un Model Registry simulado, que:

- solo se aprueba un challenger que ganó;
- rechazar quita `@challenger`;
- revertir vuelve a `@champion_anterior`;
- se puede reaprobar.

`tests/test_monitoreo.py` prueba las tres reglas del gatillo. Ver D23.
