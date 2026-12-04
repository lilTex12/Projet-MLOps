Bonjour et bienvenue d'abord ! 👋
Ce repo est dans le cadre de notre projet de MLops avec les consignes suivantes : 
- Choisir un jeu de donnees 
- Faire l'analyse et modélisation 
- Définir la problématique/objectif 
- En bonus : tracking mlflow

  

## Lancer le pipeline

Installation (Python 3.10 ou plus) :

```bash
pip install -r requirements.txt
```

Le pipeline est découpé en 4 jobs, à lancer **depuis la racine du dépôt**, dans cet ordre. Chaque job lit ce que le précédent a produit.

| # | Étape | Commande | Produit |
|---|---|---|---|
| 1 | Collecte | `python -m student_perf.application.job_collecte` | `data/raw/student_exam_performance.csv` (`--forcer` pour retélécharger depuis Kaggle) |
| 2 | Préparation & feature engineering | `python -m student_perf.application.job_preparation` | `data/processed/df_status.csv`, `data/processed/df_score.csv` |
| 3 | Entraînement | `python -m student_perf.application.job_entrainement` | `models/*.joblib`, `reports/meilleurs_parametres.json`, `reports/figures/` |
| 4 | Évaluation | `python -m student_perf.application.job_evaluation` | `reports/metriques.json` |

Les paramètres (variables supprimées, colonnes de fuite de données, grilles d'hyperparamètres, chemins) sont centralisés dans `student_perf/settings/base.py`.

### Organisation du code

- `student_perf/infrastructure/` : accès aux fichiers et à Kaggle (lecture, écriture, sauvegarde des modèles)
- `student_perf/domain/` : logique métier pure (nettoyage, modélisation, évaluation)
- `student_perf/application/` : les jobs, qui enchaînent les fonctions du domaine
- `student_perf/settings/` : constantes et configuration
- `Notebook_MLOps.ipynb` : l'analyse exploratoire et la démarche, étape par étape

Les dossiers `data/processed/`, `models/` et `reports/` ne sont pas versionnés : on les régénère en relançant les jobs.
