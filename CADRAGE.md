# Document de cadrage — Projet MLOps

> Prédire la performance et la réussite des étudiants aux examens

M2 SIAD — Data Science, groupe 2 · Sarah Carlier, Lilou Dumont, Anne Leleu

## Sommaire

1. [Contexte et consignes](#1-contexte-et-consignes)
2. [Problématique et objectifs](#2-problématique-et-objectifs)
3. [Jeu de données](#3-jeu-de-données)
4. [Périmètre et choix de méthode](#4-périmètre-et-choix-de-méthode)
5. [Livrables et critères d'évaluation](#5-livrables-et-critères-dévaluation)
6. [Organisation de l'équipe](#6-organisation-de-léquipe)
7. [Déroulé du projet](#7-déroulé-du-projet)
8. [État d'avancement](#8-état-davancement)
9. [Risques et limites](#9-risques-et-limites)
10. [Références](#10-références)

## 1. Contexte et consignes

À partir d'un jeu de données choisi par le groupe, construire un code qui couvre les étapes d'un processus de data science : **collecte, préparation des données, feature engineering et modélisation**.

Le code doit être organisé en **jobs** (un script exécutable par étape du pipeline), accompagné de **notebooks** et d'une **documentation**, et partagé sur un dépôt Git.

## 2. Problématique et objectifs

**Problématiques** (uniquement avec les informations disponibles **avant l'examen**)

1. Peut-on identifier, avant l'examen, les étudiants susceptibles d'échouer ?
2. Peut-on prédire la note finale d'un étudiant à partir de ses habitudes, son mode de vie et son environnement ?

| Objectif | Type de problème | Variable cible | Indicateurs suivis |
|---|---|---|---|
| Repérer les étudiants à risque d'échec | Classification binaire | `pass_status` (Pass / Fail) | Accuracy, rappel sur l'échec, AUC, matrice de confusion |
| Prédire la note finale | Régression | `exam_score` (0 à 100) | MAE, RMSE, R² |
| Identifier les conditions qui pèsent sur la note | Interprétation | — | Importance des variables, SHAP |

**Enjeux**

1. **Accompagner tôt les étudiants en difficulté.** Un établissement peut cibler son soutien (tutorat, suivi) sur les étudiants repérés, avant l'examen. Rater un étudiant en difficulté coûte plus cher qu'une fausse alerte : on surveille donc en priorité le **rappel sur la classe « échec »**.
2. **Réduire les inégalités par des actions concrètes.** En connaissant les conditions défavorables aux bonnes notes (habitudes de travail, mode de vie, environnement), l'établissement peut agir sur celles qui sont à sa portée : accompagnement méthodologique, accès à des tests d'entraînement, soutien face au stress… L'interprétation des modèles (SHAP) sert à repérer ces leviers.

## 3. Jeu de données

| | |
|---|---|
| Nom | Student Exam Performance & Success Dataset |
| Source | [Kaggle — mobeenfatimah](https://www.kaggle.com/datasets/mobeenfatimah/student-exam-performance-and-success-dataset) |
| Licence | CC BY-NC-SA 4.0 |
| Volume | 100 000 étudiants, 44 variables, aucun doublon |
| Nature | Semi-synthétique (généré pour simuler des comportements réalistes) |
| Taux de réussite | 77,4 % |
| Qualité | 5 à 10 % de valeurs manquantes volontairement injectées sur 7 variables |

Thèmes couverts : démographie, bases académiques, habitudes de travail, mode de vie et bien-être, technologie et examen, cibles. Description détaillée : [`data/doc_student_exams_perf.md`](data/doc_student_exams_perf.md).

## 4. Périmètre et choix de méthode

**Dans le périmètre**
- Nettoyage : valeurs manquantes, cohérence des bornes, modalités rares.
- Feature engineering : encodage ordinal et one-hot, suppression des variables qui créent une fuite de données.
- Modélisation : Random Forest et Gradient Boosting pour chaque cible, réglés par recherche en grille avec validation croisée à 5 plis.
- Interprétation : importance des variables et SHAP.
- Industrialisation : package Python `student_perf` et pipeline en 4 jobs reproductible.

**Hors périmètre**
- Déploiement d'une API ou d'une application.
- Prédiction des cibles multi-classes (`performance_grade`, `performance_level`).
- Tracking MLflow : prévu en bonus, non intégré à ce stade.

**Principaux choix**

| Sujet | Décision | Raison |
|---|---|---|
| Valeurs manquantes | Garder 3 variables utiles et retirer les lignes incomplètes, supprimer 4 variables sans effet | Tout supprimer faisait perdre 42 % des étudiants. On garde 75 155 étudiants. |
| Fuite de données | Retirer questions traitées et réussies, note en lettre, niveau de performance et l'autre cible | Ces informations ne sont connues qu'après l'examen. |
| Découpage | 80 % apprentissage / 20 % test, graine fixée à 42 | Évaluer sur des étudiants jamais vus et obtenir des résultats reproductibles. |
| Architecture du code | Couches infrastructure / domain / application / settings | Sur le modèle du dépôt de référence du cours : séparer la logique métier des accès aux fichiers. |

## 5. Livrables et critères d'évaluation

| Livrable | Contenu | Poids dans la note |
|---|---|---|
| Jobs | 4 scripts exécutables : collecte, préparation, entraînement, évaluation | 40 % |
| Notebooks | `Notebook_MLOps.ipynb` : exploration, nettoyage, modélisation, interprétation | 30 % |
| Rapport et documentation | Présentation (.pptx), `README.md`, ce document de cadrage | 30 % |

## 6. Organisation de l'équipe

| Rôle | Responsable(s) |
|---|---|
| Choix du jeu de données et problématique | Toute l'équipe |
| Analyse et modélisation | Sarah, Lilou |
| Gestion du dépôt Git (administration) | Anne |
| Tracking MLflow (bonus) | Lilou |
| Présentation | Toute l'équipe |

**Règles de travail sur GitHub**
- `main` est la version de référence.
- Chaque évolution est développée sur une branche, puis intégrée par une pull request relue par une autre personne de l'équipe.
- Les messages de commit décrivent le changement (`feat: …` pour une nouvelle fonctionnalité).
- Les fichiers produits par les jobs (`data/processed/`, `models/`, `reports/`) ne sont pas versionnés : ils se régénèrent.

## 7. Déroulé du projet

| Période | Étapes |
|---|---|
| Septembre 2026 | Cadrage, choix et documentation du jeu de données, création du package `student_perf` (nettoyage, analyse), premiers modèles Random Forest et Gradient Boosting |
| Novembre 2026 | Consolidation de la modélisation et de l'évaluation, rédaction du notebook (exploration, nettoyage, modélisation, interprétation) |
| Décembre 2026 | Pipeline en 4 jobs, documentation, présentation finale |

## 8. État d'avancement

| Étape | Statut |
|---|---|
| Choix du jeu de données | ✅ Fait |
| Problématique et objectifs | ✅ Fait |
| Nettoyage et feature engineering | ✅ Fait |
| Modélisation et interprétation | ✅ Fait |
| Notebook | ✅ Fait |
| Pipeline en 4 jobs | ✅ Fait |
| Documentation (README, cadrage) | ✅ Fait |
| Présentation | ✅ Fait |
| Tracking MLflow (bonus) | ⏳ Non intégré |

**Résultats obtenus** (échantillon de test, 15 031 étudiants)
- Classification : le Gradient Boosting repère 79 % des étudiants en échec (AUC 0,79).
- Régression : le Random Forest estime la note avec une erreur moyenne de 7,7 points sur 100 (R² 0,64).

Le détail est dans le [README](README.md#résultats).

## 9. Risques et limites

| Risque ou limite | Effet | Réponse apportée ou piste |
|---|---|---|
| Données semi-synthétiques | Conclusions non directement transposables à une vraie école | Présenter les résultats comme une démonstration de méthode |
| Fuite de données | Performances artificiellement élevées | Variables post-examen retirées dans le job de préparation |
| Lignes supprimées pour les valeurs manquantes | Perte d'un quart des étudiants | Tester l'imputation |
| Fausses alertes (environ une alerte sur deux) | Accompagnement proposé à des étudiants qui réussissent | Ajuster le seuil de décision selon l'usage |
| Grilles d'hyperparamètres réduites | Modèles sous-exploités, en particulier le Gradient Boosting de régression | Élargir la recherche, tester XGBoost et LightGBM |

## 10. Références

- Dépôt de référence du cours : [data-corentinv/tp_mlflow](https://github.com/data-corentinv/tp_mlflow)
- Jeu de données : [Kaggle — Student Exam Performance & Success Dataset](https://www.kaggle.com/datasets/mobeenfatimah/student-exam-performance-and-success-dataset)
- Enseignant référent : Corentin Vasseur
