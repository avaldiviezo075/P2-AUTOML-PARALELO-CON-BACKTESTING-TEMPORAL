# CI/CD/CT local con Jenkins (extra de la Sección 4.4)

## Por qué Jenkins

- Enunciado 4.4: el extra se logra "con un runner autohospedado de GitHub Actions **u otra herramienta
  de CI/CD local**".
- Clase 14: a la pregunta "¿también puede ser con Jenkins?", el profesor respondió "Sí, sí, sí, sí".
- El repositorio es público. El enunciado y el README del profesor (S14) exigen repo privado para un
  runner autohospedado, porque un pull request de un fork podría ejecutar código en la máquina.
  Jenkins solo **lee** la rama vigilada (revisa cada minuto si hay commits nuevos); nadie de afuera
  puede dispararlo. Esto es **propuesta propia**: interpretamos que la restricción del enunciado
  aplica al runner de GitHub.

## Qué hace (mismo flujo que `cd-autohospedado.yml` del profesor, S14)

| Etapa | Script | Qué hace | Nivel del extra |
|---|---|---|---|
| CI | `scripts/ci_local.sh` | Imagen Docker, pytest (37 pruebas), los 4 DAG cargan, datos reales p1–p12 (`scripts/validar_datos.py`) | CI local (+1) |
| CD | `scripts/cd_local.sh` 1–3 | Si el CI pasa: `docker compose up -d --build` (imagen y DAG nuevos en Airflow), CT inicial si no hay champion, gate del champion (Gini ≥ 50 %, enunciado 4.3) | CI + CD (+2) |
| CT | `scripts/cd_local.sh` 4–5 | Inferencia del mes siguiente → monitoreo → gatillo D20 → challenger y comparación D21 → si gana, queda `@challenger` esperando la aprobación humana (DAG `aprobacion_challenger`) | CI + CD + CT (+3) |

Parámetros del job (`Jenkinsfile`): `ENTRENAR` (auto, si, no), `MES` (vacío = el siguiente) y
`FORZAR_GATILLO` (gatillo forzado y declarado, enunciado 4.1). Políticas en `config.yaml`
(`cd_local`, `monitoreo.gatillo`, `monitoreo.challenger`).

## Cómo se levanta

1. Jenkins LTS (`jenkins.war`, Java 21) en `http://127.0.0.1:8090`, solo accesible desde la máquina.
2. Job de tipo Pipeline que lee el `Jenkinsfile` de `main` en GitHub (clon shallow, `core.longpaths`
   activo para las rutas largas de Windows).
3. Cada push a `main` dispara el job en menos de un minuto (`pollSCM`).
4. Hay **un solo Airflow**: el que despliega Jenkins en su carpeta de trabajo, como el runner del
   profesor en la S14 (Airflow en `http://localhost:8080`, MLflow en `http://localhost:5000`).

## Evidencia (2026-12-10, primero en una rama local)

| Ejecución | Cómo se disparó | Resultado |
|---|---|---|
| #4 | A mano (primera vez) | CI: 37 pruebas, 4 DAG, datos reales p1–p12. CD: despliegue, CT inicial (champion xgb v1, Gini test 71.0 % ≥ 50 %), inferencia p7 → monitoreo, gatillo no disparado |
| #5 | **Solo, por un commit** (46 s después) | CI y CD; inferencia p8 → monitoreo, gatillo no disparado (se mantiene el champion, no reentrena) |
| #6 | `FORZAR_GATILLO=si`, `MES=p9` | Challenger v2 comparado en p8: Gini 69.05 < 70.17 ✗, O/E 1.47 ✗, negocio ✓ → rechazado, el champion sigue (mismo resultado que D21) |

Las ejecuciones #1 a #3 fallaron al descargar el código (el repo local era un clon shallow y Windows
limita las rutas a 260 caracteres); se corrigió con clon de profundidad 1 y `core.longpaths`.

## Límites

- Corre en la laptop: si está apagada, no hay CI/CD local (el CI de GitHub sigue en cada push).
- El primer despliegue entrena el champion desde cero (unos 15 minutos).
- Si un challenger gana, Jenkins no lo aprueba: queda `@challenger` y la persona responsable decide
  con el DAG `aprobacion_challenger` (ver `docs/cd_ct.md`).
