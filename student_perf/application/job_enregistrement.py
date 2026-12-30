"""
Job 5 - Enregistrement : publie le meilleur modèle de chaque cible dans le
Model Registry de MLflow, avec l'alias « champion ».

- pass_status : le modèle qui a la meilleure AUC        -> PassStatusModel
- exam_score  : le modèle qui a la plus faible RMSE     -> ExamScoreModel

Les critères sont dans settings/base.py (REGISTRY_MLFLOW). Une fois le job
lancé, n'importe quel script peut charger le modèle retenu avec :

    mlflow.sklearn.load_model("models:/PassStatusModel@champion")

Entrées : reports/runs_mlflow.json, reports/metriques.json
Sortie  : une nouvelle version par cible dans le Model Registry

Usage :
    python -m student_perf.application.job_enregistrement
"""
import os

import mlflow

from student_perf.infrastructure.stockage import charger_json
from student_perf.infrastructure.suivi import client_mlflow
from student_perf.settings.base import (
    ALIAS_CHAMPION,
    CHEMIN_RUNS_MLFLOW,
    DOSSIER_RAPPORTS,
    REGISTRY_MLFLOW,
)


def choisir_champion(runs: dict, metriques: dict, jeu: str) -> str:
    """Renvoie le nom du meilleur modèle d'une cible selon le critère du registry."""
    critere = REGISTRY_MLFLOW[jeu]
    candidats = [nom for nom, run in runs.items() if run["jeu"] == jeu]
    choix = max if critere["plus_grand_meilleur"] else min
    return choix(candidats, key=lambda nom: metriques[nom][critere["metrique"]])


def main() -> None:
    runs = charger_json(CHEMIN_RUNS_MLFLOW)
    metriques = charger_json(os.path.join(DOSSIER_RAPPORTS, "metriques.json"))
    client = client_mlflow()

    for jeu, critere in REGISTRY_MLFLOW.items():
        nom = choisir_champion(runs, metriques, jeu)
        run = runs[nom]
        valeur = metriques[nom][critere["metrique"]]

        version = mlflow.register_model(run["model_uri"], critere["nom"])
        client.set_model_version_tag(critere["nom"], version.version, "modele", nom)
        client.set_model_version_tag(critere["nom"], version.version,
                                     critere["metrique"], str(valeur))
        client.update_model_version(
            critere["nom"], version.version,
            description=f"{nom} retenu sur le critère {critere['metrique']} = {valeur}.",
        )
        client.set_registered_model_alias(critere["nom"], ALIAS_CHAMPION, version.version)
        print(f"{critere['nom']} v{version.version} : {nom} "
              f"({critere['metrique']} = {valeur}), alias '{ALIAS_CHAMPION}'")

    print("\nEnregistrement terminé.")


if __name__ == "__main__":
    main()
