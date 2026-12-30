"""
Job 4 - Évaluation : mesure les 4 modèles sauvegardés sur le jeu de test.

- Classification : accuracy, AUC, F1, matrice de confusion
- Régression     : MAE, RMSE, R²

Entrées : models/*.joblib, data/processed/*.csv
Sortie  : reports/metriques.json

Usage :
    python -m student_perf.application.job_evaluation
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from student_perf.application.job_entrainement import MODELES, charger_jeux_decoupes
from student_perf.domain.evaluation import (
    evaluation_modele_classifier,
    evaluation_modele_regressor,
)
from student_perf.infrastructure.stockage import charger_modele, sauvegarder_json
from student_perf.settings.base import DOSSIER_MODELES, DOSSIER_RAPPORTS


def main() -> None:
    jeux = charger_jeux_decoupes()
    metriques = {}

    for nom, (_, _, jeu) in MODELES.items():
        print(f"\n=== Évaluation {nom} ===")
        modele = charger_modele(os.path.join(DOSSIER_MODELES, f"{nom}.joblib"))
        _, X_test, _, y_test = jeux[jeu]
        y_pred = modele.predict(X_test)

        if jeu == "status":
            accuracy, auc, f1, cfm = evaluation_modele_classifier(y_test, y_pred)
            metriques[nom] = {
                "accuracy": round(float(accuracy), 4),
                "auc": round(float(auc), 4),
                "f1": round(float(f1), 4),
                "matrice_confusion": cfm.tolist(),
            }
        else:
            mae, _, rmse, r2 = evaluation_modele_regressor(y_test, y_pred)
            metriques[nom] = {
                "mae": round(float(mae), 4),
                "rmse": round(float(rmse), 4),
                "r2": round(float(r2), 4),
            }

    sauvegarder_json(metriques, os.path.join(DOSSIER_RAPPORTS, "metriques.json"))
    print("\nÉvaluation terminée.")


if __name__ == "__main__":
    main()
