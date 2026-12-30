"""
Accès à MLflow : connexion au serveur de suivi et enregistrement des modèles.

Comme `extract.py` et `stockage.py`, c'est une ressource externe : les jobs
de `application/` passent par ces fonctions, et `domain/` n'importe jamais
MLflow.
"""
import warnings

import mlflow
import mlflow.sklearn
import skops.io as sio
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from student_perf.settings.base import MLFLOW_TRACKING_URI

# Les jeux préparés n'ont pas de valeurs manquantes : l'avertissement de MLflow
# sur les colonnes entières dans la signature ne nous concerne pas.
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")


def initialiser_mlflow(nom_experience: str) -> None:
    """Se connecte au serveur de suivi et active l'expérience (créée si besoin)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(nom_experience)


def client_mlflow() -> MlflowClient:
    """Client MLflow branché sur le même serveur de suivi que les jobs."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient()


def journaliser_modele(modele, X_exemple) -> str:
    """
    Enregistre un modèle scikit-learn dans le run actif et renvoie son URI.

    La signature (colonnes attendues et type de sortie) est déduite d'un
    échantillon du jeu d'entraînement. MLflow 3 sérialise avec skops : on
    déclare comme sûrs les types présents dans NOTRE modèle.
    """
    signature = infer_signature(X_exemple, modele.predict(X_exemple))
    info = mlflow.sklearn.log_model(
        sk_model=modele,
        name="model",
        signature=signature,
        input_example=X_exemple.head(3),
        skops_trusted_types=sio.get_untrusted_types(data=sio.dumps(modele)),
    )
    return info.model_uri
