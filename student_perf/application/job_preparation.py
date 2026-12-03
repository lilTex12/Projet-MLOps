"""
Job 2 - Préparation & feature engineering : du CSV brut aux deux jeux prêts
pour la modélisation.

Nettoyage (bornes, valeurs manquantes), encodage ordinal / one-hot et retrait
des variables qui causent une fuite de données. Toute la logique est dans
`pipeline_nettoyage.run_pipeline` ; ce job ne fait que lire et écrire.

Entrée  : data/raw/student_exam_performance.csv
Sorties : data/processed/df_status.csv (cible pass_status)
          data/processed/df_score.csv  (cible exam_score)

Usage :
    python -m student_perf.application.job_preparation
"""
from student_perf.application.pipeline_nettoyage import run_pipeline
from student_perf.infrastructure.extract import charger_dataset_local
from student_perf.infrastructure.stockage import sauvegarder_csv
from student_perf.settings.base import (
    CHEMIN_DATA_RAW,
    CHEMIN_DF_SCORE,
    CHEMIN_DF_STATUS,
)


def main() -> None:
    df_brut = charger_dataset_local(CHEMIN_DATA_RAW)
    jeux = run_pipeline(df_brut)
    sauvegarder_csv(jeux["df_status"], CHEMIN_DF_STATUS)
    sauvegarder_csv(jeux["df_score"], CHEMIN_DF_SCORE)
    print("Préparation terminée.")


if __name__ == "__main__":
    main()
