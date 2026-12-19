"""
Job 1 - Collecte : récupère le jeu de données brut dans data/raw/.

Si le CSV est déjà versionné dans le dépôt, le job vérifie simplement qu'il
est lisible. Avec --forcer, il le retélécharge depuis Kaggle.

Usage :
    python -m student_perf.application.job_collecte
    python -m student_perf.application.job_collecte --forcer
"""
import argparse
import os

from student_perf.infrastructure import recuperer_dataset_kaggle
from student_perf.infrastructure.extract import charger_dataset_local
from student_perf.infrastructure.stockage import sauvegarder_csv
from student_perf.settings.base import CHEMIN_DATA_RAW, DATASET_KAGGLE


def main(forcer: bool = False) -> None:
    if forcer or not os.path.exists(CHEMIN_DATA_RAW):
        df, _, _ = recuperer_dataset_kaggle(DATASET_KAGGLE)
        sauvegarder_csv(df, CHEMIN_DATA_RAW)
    else:
        df = charger_dataset_local(CHEMIN_DATA_RAW)
        print(f"Jeu brut déjà présent : {CHEMIN_DATA_RAW}")

    print(f"Collecte terminée : {df.shape[0]} lignes, {df.shape[1]} colonnes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--forcer", action="store_true",
                        help="retélécharger depuis Kaggle même si le CSV existe")
    main(parser.parse_args().forcer)
