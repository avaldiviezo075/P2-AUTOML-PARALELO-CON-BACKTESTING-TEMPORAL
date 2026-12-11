// CI/CD/CT local con Jenkins (extra de la Seccion 4.4). Mismo flujo que
// .github/workflows/cd-autohospedado.yml del repo del profesor (S14), con Jenkins en lugar de un
// runner autohospedado (el repo es publico; clase 14: Jenkins tambien sirve).
//   CI    : imagen, pytest, DAG que cargan y datos reales (scripts/ci_local.sh)
//   CD/CT : si el CI pasa, despliega en Airflow, gate del champion, inferencia del mes siguiente,
//           monitoreo y gatillo D20 -> challenger D21 -> aprobacion humana (scripts/cd_local.sh)
pipeline {
  agent any
  triggers { pollSCM('* * * * *') }          // revisa la rama cada minuto: cada commit dispara el flujo
  options { disableConcurrentBuilds(); timestamps() }
  parameters {
    choice(name: 'ENTRENAR', choices: ['auto', 'si', 'no'], description: 'CT inicial: auto = solo si no hay champion')
    string(name: 'MES', defaultValue: '', description: 'Mes a procesar (vacio = el siguiente al ultimo procesado)')
    choice(name: 'FORZAR_GATILLO', choices: ['no', 'si'], description: 'Gatillo forzado y declarado (enunciado 4.1)')
  }
  stages {
    stage('CI') {
      steps { bat '"C:\\Program Files\\Git\\bin\\bash.exe" scripts/ci_local.sh' }
    }
    stage('CD / CT') {
      environment {
        ENTRENAR = "${params.ENTRENAR ?: 'auto'}"
        MES = "${params.MES ?: ''}"
        FORZAR_GATILLO = "${params.FORZAR_GATILLO ?: 'no'}"
      }
      steps { bat '"C:\\Program Files\\Git\\bin\\bash.exe" scripts/cd_local.sh' }
    }
  }
}
