# Projet MLOps : Prédire la réussite des étudiants aux examens

Projet de M2 SIAD DS G2 : un pipeline de machine learning de bout en bout, de la collecte des données jusqu'à l'évaluation des modèles, organisé en scripts exécutables (« jobs ») et documenté dans un notebook.

**Équipe** : Sarah Carlier, Lilou Dumont, Anne Leleu

## Sommaire

1. [Problématique](#problématique)
2. [Données](#données)
3. [Démarche](#démarche)
4. [Résultats](#résultats)
5. [Organisation du dépôt](#organisation-du-dépôt)
6. [Installer et lancer le pipeline](#installer-et-lancer-le-pipeline)
7. [Limites et pistes](#limites-et-pistes)

## Problématique

Avec uniquement les informations connues **avant l'examen** (habitudes de travail, résultats passés, mode de vie, environnement), peut-on :

1. **repérer les étudiants qui risquent d'échouer ?** → classification sur `pass_status` (réussite / échec) ;
2. **estimer leur note finale ?** → régression sur `exam_score` (note sur 100).

L'enjeu est d'identifier assez tôt les étudiants en difficulté pour leur proposer un accompagnement.

## Données

| | |
|---|---|
| Jeu de données | [Student Exam Performance & Success Dataset](https://www.kaggle.com/datasets/mobeenfatimah/student-exam-performance-and-success-dataset) (Kaggle, Mobeen Fatima) |
| Licence | CC BY-NC-SA 4.0 |
| Taille | 100 000 étudiants, 44 variables |
| Taux de réussite | 77,4 % |
| Nature | Données **semi-synthétiques** : générées pour reproduire des comportements réalistes, pas issues d'une vraie école |

Les 44 variables couvrent 6 thèmes : démographie, bases académiques, habitudes de travail, mode de vie et bien-être, technologie et examen, et 4 variables cibles (`exam_score`, `pass_status`, `performance_grade`, `performance_level`). Le dictionnaire complet est dans [`data/doc_student_exams_perf.md`](data/doc_student_exams_perf.md).

## Démarche

**1. Nettoyage**
- Pas de doublons, pas de valeurs aberrantes (bornes vérifiées : pourcentages entre 0 et 100, heures entre 0 et 24…).
- 7 variables contiennent des valeurs manquantes. Supprimer toutes les lignes incomplètes ferait perdre 42 % des étudiants. Nous avons donc testé le lien de chaque variable avec la réussite :
  - on **garde** les 3 variables liées à la réussite (taux de présence, gestion du temps, moyenne précédente) et on retire les lignes où elles manquent ;
  - on **supprime** les 4 variables sans effet (qualité des notes, qualité du sommeil, diplôme des parents, accès à un équipement).
- Résultat : **75 155 étudiants** conservés.

**2. Feature engineering**
- Encodage **ordinal** pour les variables ordonnées (revenu, motivation, participation, difficulté de l'examen…).
- Encodage **one-hot** pour les variables sans ordre (genre, type d'établissement, lieu de vie, méthode de révision).

**3. Fuite de données**
On retire tout ce qui n'est connu qu'après l'examen : nombre de questions traitées et réussies, note en lettre, niveau de performance, et l'autre cible. Un jeu préparé est produit pour chaque cible (`df_status`, `df_score`).

**4. Modélisation**
- Découpage 80 % apprentissage / 20 % test (graine fixée à 42 pour la reproductibilité).
- Deux familles de modèles par cible : **Random Forest** et **Gradient Boosting**.
- Hyperparamètres choisis par recherche en grille (`GridSearchCV`) avec validation croisée à 5 plis.
- Interprétation des modèles avec l'importance des variables et SHAP.

**5. Suivi avec MLflow**
- Chaque entraînement crée un run MLflow par modèle : grille testée, meilleurs paramètres, courbe de validation croisée, modèle sérialisé, puis métriques de test.
- Une expérience par cible : `Prediction_Pass_Status` et `Prediction_Exam_Score`.
- Le meilleur modèle de chaque cible est publié dans le Model Registry (`PassStatusModel`, `ExamScoreModel`) avec l'alias `champion` : meilleure AUC pour la classification, plus faible RMSE pour la régression.

## Résultats

Résultats sur l'échantillon de test (15 031 étudiants jamais vus par les modèles).

**Classification : réussite ou échec** — modèle retenu : **Gradient Boosting**

| | Random Forest | Gradient Boosting |
|---|---|---|
| Accuracy | 73,5 % | **78,8 %** |
| Rappel sur l'échec | 73,9 % | **79,3 %** |
| AUC | 0,74 | **0,79** |

Le Gradient Boosting repère environ 8 étudiants en échec sur 10.

**Régression : note finale** — modèle retenu : **Random Forest**

| | Random Forest | Gradient Boosting |
|---|---|---|
| Erreur moyenne (MAE) | **7,7 pts / 100** | 8,1 pts / 100 |
| RMSE | **9,6 pts** | 10,2 pts |
| R² | **0,64** | 0,59 |

L'erreur moyenne correspond à environ 1,5 point sur 20 : le modèle donne une tendance fiable, pas la note exacte.

**Ce qui pèse le plus** : les résultats passés et le travail régulier (heures de révision, tests d'entraînement, jours de préparation). Le lieu de vie et le type d'établissement ont peu d'effet.

Après un lancement du pipeline, les métriques exactes sont écrites dans `reports/metriques.json`.

## Organisation du dépôt

```
Projet-MLOps/
├── data/
│   ├── raw/                  CSV brut d'origine (versionné)
│   └── processed/            df_status.csv, df_score.csv (produits par les jobs)
├── student_perf/             le package Python du projet
│   ├── infrastructure/       fichiers, téléchargement Kaggle, connexion à MLflow
│   ├── domain/               nettoyage, analyse, modélisation, évaluation
│   ├── application/          les 5 jobs du pipeline
│   └── settings/             paramètres centralisés (variables, grilles, chemins)
├── models/                   modèles entraînés .joblib (produits par les jobs)
├── reports/                  métriques, meilleurs paramètres, figures (produits par les jobs)
├── Notebook_MLOps.ipynb      l'analyse complète, étape par étape
├── Notebook_MLflow.ipynb     lance les jobs et explore les runs MLflow
├── mlflow.db, mlruns/        suivi MLflow (produits par les jobs)
├── CADRAGE.md                document de cadrage du projet
├── requirements.txt
└── README.md
```

Le code suit une architecture en couches :
- `domain/` contient la logique métier, sans lecture ni écriture de fichiers ;
- `infrastructure/` gère tous les accès aux fichiers, à Kaggle et à MLflow ;
- `application/` enchaîne les fonctions du domaine dans les jobs ;
- `settings/` regroupe les règles et paramètres : un seul endroit à modifier.

Les dossiers `data/processed/`, `models/`, `reports/`, `mlruns/` et la base `mlflow.db` ne sont pas versionnés (voir `.gitignore`) : on les régénère en relançant les jobs.

## Installer et lancer le pipeline

**Installation** (Python 3.10 ou plus) :

```bash
git clone https://github.com/lilTex12/Projet-MLOps.git
cd Projet-MLOps
pip install -r requirements.txt
```

**Lancement** : les 5 jobs se lancent **depuis la racine du dépôt**, dans cet ordre. Chaque job lit ce que le précédent a produit.

| # | Étape | Commande | Produit |
|---|---|---|---|
| 1 | Collecte | `python -m student_perf.application.job_collecte` | `data/raw/student_exam_performance.csv` |
| 2 | Préparation et feature engineering | `python -m student_perf.application.job_preparation` | `data/processed/df_status.csv`, `data/processed/df_score.csv` |
| 3 | Entraînement | `python -m student_perf.application.job_entrainement` | `models/*.joblib`, `reports/meilleurs_parametres.json`, `reports/figures/`, un run MLflow par modèle |
| 4 | Évaluation | `python -m student_perf.application.job_evaluation` | `reports/metriques.json`, métriques dans les runs MLflow |
| 5 | Enregistrement | `python -m student_perf.application.job_enregistrement` | modèles `champion` dans le Model Registry |

- Le CSV brut est déjà dans le dépôt : le job de collecte vérifie simplement qu'il est lisible. L'option `--forcer` le retélécharge depuis Kaggle (connexion internet nécessaire).
- L'entraînement est l'étape la plus longue (une dizaine de minutes sur un ordinateur portable).
- Pour modifier les variables supprimées, les colonnes de fuite ou les grilles d'hyperparamètres : `student_perf/settings/base.py`.

**MLflow** : après les jobs, l'interface se lance depuis la racine du dépôt avec `mlflow ui --backend-store-uri sqlite:///mlflow.db` (puis http://127.0.0.1:5000). Pour écrire ailleurs (Drive sur Colab, serveur MLflow partagé), il suffit de définir la variable d'environnement `MLFLOW_TRACKING_URI` avant de lancer les jobs. Un modèle retenu se recharge avec `mlflow.sklearn.load_model("models:/PassStatusModel@champion")`.

**Notebooks** : `Notebook_MLOps.ipynb` raconte l'analyse (exploration, nettoyage, encodage, modèles, interprétation) en appelant les fonctions du package. `Notebook_MLflow.ipynb` lance les jobs puis compare les runs, affiche les modèles du registry et fait des prédictions avec les champions. Les deux se lancent depuis la racine du dépôt.

## Limites et pistes

- **Données semi-synthétiques** : les liens observés reflètent la façon dont le jeu a été généré ; ils sont à confirmer sur des données réelles.
- **Grilles d'hyperparamètres réduites** : le Gradient Boosting de régression retenu reste très simple (20 arbres de profondeur 1). Élargir la recherche ou tester XGBoost et LightGBM pourrait améliorer les résultats.
- **Valeurs manquantes** : des lignes ont été supprimées ; une imputation permettrait de garder plus d'étudiants.
