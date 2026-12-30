"""
Constantes et configuration centralisées.

Avant : ces dictionnaires étaient définis en dur au milieu du notebook
(cellules 36 et 44). Maintenant : un seul endroit à modifier si les règles
métier changent, importé partout où c'est nécessaire.
"""

# Bornes théoriques des variables quantitatives (cellule 36 du notebook)
REGLES_BORNES_THEORIQUES = {
    # note sur 10
    'previous_gpa': (0, 10),
    'stress_level': (0, 10),
    'exam_anxiety_level': (0, 10),

    # Pourcentages
    'time_management_score': (0, 100),
    'attendance_percentage': (0, 100),
    'exam_score': (0, 100),
    'final_grade': (0, 100),
    'previous_examen_score': (0, 100),
    'assignment_completion_rate': (0, 100),
    'questions_attempted': (0, 100),
    'questions_correct': (0, 100),

    # Temps et durées
    'study_hours_per_day': (0, 24),
}

# Variables qualitatives ordinales et leur mapping (cellule 44 du notebook)
DICT_VAR_QUALI_ORDINAL = {
    'family_income': {'Low': 4, 'Lower-Middle': 3, 'Middle': 2, 'Upper-Middle': 1, 'High': 0},
    'parent_education': {'High School': 4, 'Associate': 3, 'Bachelor': 2, 'Master': 1, 'Doctorate': 0},
    'class_participation': {'Low': 2, 'Medium': 1, 'High': 0},
    'study_consistency': {'Low': 2, 'Medium': 1, 'High': 0},
    'study_environment': {'Quiet': 2, 'Moderate': 1, 'Noisy': 0},
    'notes_quality': {'Poor': 2, 'Average': 1, 'Excellent': 0},
    'sleep_quality': {'Poor': 3, 'Fair': 2, 'Good': 1, 'Excellent': 0},
    'break_frequency': {'Rarely': 2, 'Occasionally': 1, 'Frequently': 0},
    'motivation_level': {'Low': 2, 'Medium': 1, 'High': 0},
    'educational_app_usage': {'Low': 2, 'Moderate': 1, 'High': 0},
    'exam_difficulty': {'Easy': 2, 'Medium': 1, 'Hard': 0},
    'performance_grade': {'F': 4, 'D': 3, 'C': 2, 'B': 1, 'A': 0},
    'performance_level': {'Low': 2, 'Medium': 1, 'High': 0},
    'pass_status': {'Fail': 0, 'Pass': 1},
}

CHEMIN_DATA_RAW = "data/raw/student_exam_performance.csv"


# --------------------------------------------------------------------------
# Paramètres du pipeline en jobs (student_perf/application/job_*.py)
# --------------------------------------------------------------------------

DATASET_KAGGLE = "mobeenfatimah/student-exam-performance-and-success-dataset"

# Dossiers produits par les jobs (chacun lit le résultat du précédent)
DOSSIER_DATA_PROCESSED = "data/processed"
CHEMIN_DF_STATUS = "data/processed/df_status.csv"
CHEMIN_DF_SCORE = "data/processed/df_score.csv"
DOSSIER_MODELES = "models"
DOSSIER_RAPPORTS = "reports"

# Préparation (cellules 49 à 55 du notebook)
VARIABLES_REINJECTEES = ['attendance_percentage', 'time_management_score', 'previous_gpa']
VARIABLES_A_SUPPRIMER = ['notes_quality', 'sleep_quality', 'parent_education', 'device_availability']

# Fuite de données : variables connues seulement après l'examen
COLONNES_FUITE_STATUS = [
    "performance_grade", "exam_score", "performance_level",
    "questions_correct", "questions_attempted",
]
COLONNES_FUITE_SCORE = [
    "performance_grade", "pass_status", "performance_level",
    "questions_correct", "questions_attempted",
]

CIBLE_STATUS = "pass_status"
CIBLE_SCORE = "exam_score"
RANDOM_STATE = 42

# Grilles d'hyperparamètres du notebook. La valeur max_depth=0 a été retirée :
# scikit-learn la refuse, donc un tiers des combinaisons échouait sans rien apporter.
GRILLE_RF_STATUS = {"n_estimators_list": [1, 2, 5, 10], "max_depth_list": [1, 2]}
GRILLE_GB_STATUS = {
    "n_estimators_list": [1, 2, 5, 10],
    "learning_rate_list": [0.01, 0.05, 0.1, 1],
    "max_depth_list": [1, 2],
}
GRILLE_RF_SCORE = {"n_estimators_list": [1, 2, 5, 10, 200], "max_depth_list": [1, 2, 12]}
GRILLE_GB_SCORE = {
    "n_estimators_list": [1, 2, 10, 20],
    "learning_rate_list": [0.01, 0.05, 1],
    "max_depth_list": [1, 12],
}


# --------------------------------------------------------------------------
# Suivi des expériences avec MLflow
# --------------------------------------------------------------------------

import os

# Par défaut, une base SQLite à la racine du dépôt (non versionnée).
# Pour Colab / Drive : définir la variable d'environnement MLFLOW_TRACKING_URI
# avant de lancer les jobs, sans toucher au code.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

# Une expérience par cible
EXPERIENCES_MLFLOW = {
    "status": "Prediction_Pass_Status",
    "score": "Prediction_Exam_Score",
}

# Noms des modèles dans le Model Registry et critère de choix du champion
# (métrique, True si « plus grand = meilleur »)
REGISTRY_MLFLOW = {
    "status": {"nom": "PassStatusModel", "metrique": "auc", "plus_grand_meilleur": True},
    "score": {"nom": "ExamScoreModel", "metrique": "rmse", "plus_grand_meilleur": False},
}
ALIAS_CHAMPION = "champion"

# Fichier qui relie chaque modèle entraîné à son run MLflow
CHEMIN_RUNS_MLFLOW = "reports/runs_mlflow.json"
