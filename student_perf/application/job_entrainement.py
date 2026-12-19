"""
Job 3 - Entraînement : optimise et entraîne les 4 modèles du notebook.

- pass_status (classification) : Random Forest et Gradient Boosting
- exam_score  (régression)     : Random Forest et Gradient Boosting

Les hyperparamètres sont choisis par GridSearchCV (grilles dans
settings/base.py). Chaque modèle est sauvegardé dans models/, ses meilleurs
paramètres dans reports/meilleurs_parametres.json et la courbe de validation
croisée dans reports/figures/.

Suivi MLflow : chaque modèle a son run, dans l'expérience de sa cible
(Prediction_Pass_Status ou Prediction_Exam_Score). On y enregistre les
paramètres (grille testée et meilleurs paramètres), la courbe de validation
croisée et le modèle. Les identifiants des runs sont écrits dans
reports/runs_mlflow.json pour que job_evaluation y ajoute les métriques.

Entrées : data/processed/df_status.csv, data/processed/df_score.csv
Sorties : models/*.joblib, reports/meilleurs_parametres.json, reports/figures/*.png,
          reports/runs_mlflow.json, un run MLflow par modèle

Usage :
    python -m student_perf.application.job_entrainement
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")  # pas de fenêtre graphique en script

import warnings

import matplotlib.pyplot as plt
import mlflow

from student_perf.domain.modelisation import (
    gradient_boosting_classifier,
    gradient_boosting_regressor,
    random_forest_classifier,
    random_forest_regressor,
    separer_train_test,
    separer_train_test_regressor,
)
from student_perf.infrastructure.extract import charger_csv
from student_perf.infrastructure.stockage import sauvegarder_json, sauvegarder_modele
from student_perf.infrastructure.suivi import initialiser_mlflow, journaliser_modele
from student_perf.settings.base import (
    CHEMIN_DF_SCORE,
    CHEMIN_RUNS_MLFLOW,
    CHEMIN_DF_STATUS,
    CIBLE_SCORE,
    CIBLE_STATUS,
    DOSSIER_MODELES,
    DOSSIER_RAPPORTS,
    EXPERIENCES_MLFLOW,
    GRILLE_GB_SCORE,
    GRILLE_GB_STATUS,
    GRILLE_RF_SCORE,
    GRILLE_RF_STATUS,
    RANDOM_STATE,
)

warnings.filterwarnings("ignore", message=".*non-interactive.*")

# Les fonctions du domaine affichent la courbe de validation croisée avec
# plt.show(), qui ferme la figure en mode script. On remplace plt.show par
# une sauvegarde dans reports/figures/ pour garder le graphique.
_figure_courante = {"chemin": None}


def _sauvegarder_au_lieu_d_afficher(*args, **kwargs) -> None:
    if _figure_courante["chemin"]:
        plt.savefig(_figure_courante["chemin"], dpi=120, bbox_inches="tight")
    plt.close("all")


plt.show = _sauvegarder_au_lieu_d_afficher

MODELES = {
    # nom : (fonction d'entraînement, grille, jeu)
    "rf_status": (random_forest_classifier, GRILLE_RF_STATUS, "status"),
    "gb_status": (gradient_boosting_classifier, GRILLE_GB_STATUS, "status"),
    "rf_score": (random_forest_regressor, GRILLE_RF_SCORE, "score"),
    "gb_score": (gradient_boosting_regressor, GRILLE_GB_SCORE, "score"),
}

CIBLES = {"status": CIBLE_STATUS, "score": CIBLE_SCORE}


def charger_jeux_decoupes() -> dict:
    """
    Recharge les jeux préparés et refait le même découpage train/test que le
    notebook (80/20, random_state fixé). Réutilisé par job_evaluation pour
    évaluer les modèles sur exactement le même jeu de test.
    """
    df_status = charger_csv(CHEMIN_DF_STATUS)
    df_score = charger_csv(CHEMIN_DF_SCORE)
    return {
        "status": separer_train_test(df_status, CIBLE_STATUS, random_state=RANDOM_STATE),
        "score": separer_train_test_regressor(df_score, CIBLE_SCORE, random_state=RANDOM_STATE),
    }


def main() -> None:
    jeux = charger_jeux_decoupes()
    os.makedirs(os.path.join(DOSSIER_RAPPORTS, "figures"), exist_ok=True)
    meilleurs_parametres = {}
    runs_mlflow = {}

    for nom, (entrainer, grille, jeu) in MODELES.items():
        print(f"\n=== Entraînement {nom} ===")
        X_train, X_test, y_train, y_test = jeux[jeu]
        chemin_figure = os.path.join(DOSSIER_RAPPORTS, "figures", f"cv_{nom}.png")
        _figure_courante["chemin"] = chemin_figure

        initialiser_mlflow(EXPERIENCES_MLFLOW[jeu])
        with mlflow.start_run(run_name=nom) as run:
            modele, params, _ = entrainer(X_train, y_train, X_test, y_test, **grille)

            mlflow.log_params({
                "modele": nom,
                "algorithme": type(modele).__name__,
                "cible": CIBLES[jeu],
                "random_state": RANDOM_STATE,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "n_variables": X_train.shape[1],
            })
            # La grille testée, puis les meilleurs paramètres retenus par GridSearchCV
            mlflow.log_params({f"grille__{k}": str(v) for k, v in grille.items()})
            mlflow.log_params({f"best__{k}": v for k, v in params.items()})
            mlflow.log_artifact(chemin_figure, artifact_path="figures")
            model_uri = journaliser_modele(modele, X_train.head(100))

        sauvegarder_modele(modele, os.path.join(DOSSIER_MODELES, f"{nom}.joblib"))
        meilleurs_parametres[nom] = params
        runs_mlflow[nom] = {
            "jeu": jeu,
            "experience": EXPERIENCES_MLFLOW[jeu],
            "run_id": run.info.run_id,
            "model_uri": model_uri,
        }

    sauvegarder_json(meilleurs_parametres,
                     os.path.join(DOSSIER_RAPPORTS, "meilleurs_parametres.json"))
    sauvegarder_json(runs_mlflow, CHEMIN_RUNS_MLFLOW)
    print("\nEntraînement terminé.")


if __name__ == "__main__":
    main()
