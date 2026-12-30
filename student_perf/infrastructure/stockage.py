"""
Lecture / écriture des fichiers produits par les jobs (CSV, modèles, métriques).

Comme `extract.py`, c'est le seul endroit qui touche au disque : les jobs
de `application/` appellent ces fonctions au lieu d'ouvrir les fichiers eux-mêmes.
"""
import json
import os

import joblib
import pandas as pd


def sauvegarder_csv(df: pd.DataFrame, chemin: str) -> None:
    """Écrit un DataFrame en CSV en créant le dossier si besoin."""
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    df.to_csv(chemin, index=False)
    print(f"Écrit : {chemin} ({len(df)} lignes, {df.shape[1]} colonnes)")


def sauvegarder_modele(modele, chemin: str) -> None:
    """Sérialise un modèle entraîné avec joblib."""
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    joblib.dump(modele, chemin)
    print(f"Modèle sauvegardé : {chemin}")


def charger_modele(chemin: str):
    """Recharge un modèle sauvegardé par `sauvegarder_modele`."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(
            f"{chemin} introuvable : lancez d'abord job_entrainement."
        )
    return joblib.load(chemin)


def sauvegarder_json(donnees: dict, chemin: str) -> None:
    """Écrit un dictionnaire en JSON lisible (accents conservés)."""
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=2, ensure_ascii=False)
    print(f"Écrit : {chemin}")


def charger_json(chemin: str) -> dict:
    """Relit un fichier JSON écrit par `sauvegarder_json`."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(
            f"{chemin} introuvable : lancez d'abord job_entrainement."
        )
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)
