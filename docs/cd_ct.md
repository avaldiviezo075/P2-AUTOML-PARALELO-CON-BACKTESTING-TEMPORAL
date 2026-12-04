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

En Airflow (http://localhost:8080) → `aprobacion_challenger` → *Trigger DAG w/ config*. El tablero
tiene un botón que abre este DAG y muestra los JSON:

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

## Cómo se revierte

`revertir` mueve `@champion` a la versión guardada en `@champion_anterior`, en un solo paso, **sin
reentrenar** (es como volver al entorno anterior en el patrón blue/green del PDF S14, y como el plan
de contingencia de la clase 11: "utilizar el del mes anterior"). La versión revertida queda con
`decision = revertido`. La inferencia siguiente carga el modelo por alias, así que el cambio aplica
al próximo mes sin tocar código.

## Ciclo demostrado (datos reales, sin forzar)

En este ciclo el champion inicial v1 es `lda`: se eligió antes de actualizar D8. Una corrida desde
cero con el código actual elige `xgb` como v1. Así se comprobó en una prueba con un clon limpio del
repositorio el 2026-12-04, por lo que los números de una nueva corrida no coinciden con los de esta
tabla.

| Paso | Evidencia |
|---|---|
| Gatillo | Al monitorear p12 (mide p11): concept drift confirmado en p10 y p11 (regla 1, D20) |
| Challenger | v7 `xgb`, entrenado con p5–p9, referencia p10 |
| Comparación en p11 | Gini 65.7 → **71.9**, O/E **0.92**, ganancia top 20 % −43 450 → **+13 050**: **gana** (`comparacion_v7.json`) |
| Aprobación | Run de Airflow `demo_aprobar_v7` → `@champion` = v7, `@champion_anterior` = v1 |
| Inferencia con el nuevo champion | Run `demo_inferencia_p12_v7`: 241 600 clientes puntuados con v7; el monitoreo se disparó solo |
| Reversión | Run `demo_revertir_v7` → `@champion` = v1 en un paso |
| Reaprobación | Run `demo_reaprobar_v7` → estado final `@champion` = v7, `@champion_anterior` = v1 |

Antes de este ciclo hubo cinco challengers que **perdieron** (v2–v6), cada uno trazado con su
comparación: así quedó demostrado también el camino de rechazo por política (D21). Una demostración
anterior que aprobaba un challenger que había perdido se corrigió, porque contradecía la política;
queda en el historial marcada como superada.

## Qué prueba el CI de este flujo

`tests/test_challenger.py` prueba, con un Model Registry simulado, que:

- solo se aprueba un challenger que ganó;
- rechazar quita `@challenger`;
- revertir vuelve a `@champion_anterior`;
- se puede reaprobar.

`tests/test_monitoreo.py` prueba las tres reglas del gatillo. Ver D23.
