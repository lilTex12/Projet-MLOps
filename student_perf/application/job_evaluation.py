"""
Job 4 - Évaluation : mesure les 4 modèles sauvegardés sur le jeu de test.

- Classification : accuracy, AUC, F1, rappel sur l'échec, matrice de confusion
- Régression     : MAE, RMSE, R²

Les métriques sont aussi ajoutées au run MLflow de chaque modèle (retrouvé
grâce à reports/runs_mlflow.json) : paramètres, modèle et résultats sont
ainsi réunis dans le même run.

Entrées : models/*.joblib, data/processed/*.csv, reports/runs_mlflow.json
Sortie  : reports/metriques.json, métriques dans les runs MLflow

Usage :
    python -m student_perf.application.job_evaluation
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import mlflow

from student_perf.application.job_entrainement import MODELES, charger_jeux_decoupes
from student_perf.domain.evaluation import (
    evaluation_modele_classifier,
    evaluation_modele_regressor,
)
from student_perf.infrastructure.stockage import (
    charger_json,
    charger_modele,
    sauvegarder_json,
)
from student_perf.infrastructure.suivi import initialiser_mlflow
from student_perf.settings.base import (
    CHEMIN_RUNS_MLFLOW,
    DOSSIER_MODELES,
    DOSSIER_RAPPORTS,
)


def main() -> None:
    jeux = charger_jeux_decoupes()
    runs_mlflow = charger_json(CHEMIN_RUNS_MLFLOW)
    metriques = {}

    for nom, (_, _, jeu) in MODELES.items():
        print(f"\n=== Évaluation {nom} ===")
        modele = charger_modele(os.path.join(DOSSIER_MODELES, f"{nom}.joblib"))
        _, X_test, _, y_test = jeux[jeu]
        y_pred = modele.predict(X_test)

        if jeu == "status":
            accuracy, auc, f1, cfm = evaluation_modele_classifier(y_test, y_pred)
            # Ligne 0 de la matrice = vrais échecs (pass_status : Fail = 0)
            rappel_echec = cfm[0, 0] / cfm[0].sum()
            metriques[nom] = {
                "accuracy": round(float(accuracy), 4),
                "auc": round(float(auc), 4),
                "f1": round(float(f1), 4),
                "rappel_echec": round(float(rappel_echec), 4),
                "matrice_confusion": cfm.tolist(),
            }
        else:
            mae, _, rmse, r2 = evaluation_modele_regressor(y_test, y_pred)
            metriques[nom] = {
                "mae": round(float(mae), 4),
                "rmse": round(float(rmse), 4),
                "r2": round(float(r2), 4),
            }

        # Ajout des métriques au run créé par job_entrainement
        run = runs_mlflow[nom]
        initialiser_mlflow(run["experience"])
        with mlflow.start_run(run_id=run["run_id"]):
            mlflow.log_metrics({k: v for k, v in metriques[nom].items()
                                if k != "matrice_confusion"})
            if "matrice_confusion" in metriques[nom]:
                mlflow.log_dict({"matrice_confusion": metriques[nom]["matrice_confusion"]},
                                "matrice_confusion.json")

    sauvegarder_json(metriques, os.path.join(DOSSIER_RAPPORTS, "metriques.json"))
    print("\nÉvaluation terminée.")


if __name__ == "__main__":
    main()
