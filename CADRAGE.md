# Document de cadrage — Projet MLOps

> Prédire la performance et la réussite des étudiants aux examens

M2 SIAD — Data Science, groupe 2 · Sarah Carlier, Lilou Dumont, Anne Leleu

## Sommaire

1. [Contexte et consignes](#1-contexte-et-consignes)
2. [Problématique et objectifs](#2-problématique-et-objectifs)
3. [Jeu de données](#3-jeu-de-données)
4. [Périmètre et choix de méthode](#4-périmètre-et-choix-de-méthode)
5. [Livrables et critères d'évaluation](#5-livrables-et-critères-dévaluation)
6. [Déroulé du projet](#6-déroulé-du-projet)
7. [Risques et limites](#7-risques-et-limites)
8. [Références](#8-références)

## 1. Contexte et consignes

À partir d'un jeu de données choisi par nous toutes, construire un code qui couvre les étapes d'un processus de data science : **collecte, préparation des données, feature engineering et modélisation**.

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

1. **Accompagner tôt les étudiants en difficulté.** Un établissement peut cibler son soutien (tutorat, suivi) sur les étudiants repérés, avant l'examen. 
2. **Réduire les inégalités par des actions concrètes.** En connaissant les conditions défavorables aux bonnes notes (habitudes de travail, mode de vie, environnement), l'établissement peut agir sur celles qui sont à sa portée : accompagnement méthodologique, accès à des tests d'entraînement, soutien face au stress… 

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

- Nettoyage : valeurs manquantes, cohérence des bornes, modalités rares.
- Feature engineering : encodage ordinal et one-hot, suppression des variables qui créent une fuite de données.
- Modélisation : Random Forest et Gradient Boosting pour chaque cible, réglés par recherche en grille avec validation croisée à 5 plis.
- Interprétation : importance des variables et SHAP.
- Industrialisation : package Python `student_perf` et pipeline en 4 jobs reproductible.

*En bonus* : tracking ML Flow 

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

## 6. Déroulé du projet

| Période | Étapes |
|---|---|
| Septembre 2026 | Cadrage, choix et documentation du jeu de données, création du package `student_perf` (nettoyage, analyse), premiers modèles Random Forest et Gradient Boosting |
| Novembre 2026 | Consolidation de la modélisation et de l'évaluation, rédaction du notebook (exploration, nettoyage, modélisation, interprétation) |
| Décembre 2026 | Pipeline en 4 jobs, documentation, présentation finale |

## 7. Risques et limites

| Risque ou limite | Effet | Réponse apportée ou piste |
|---|---|---|
| Données semi-synthétiques | Conclusions non directement transposables à une vraie école | Présenter les résultats comme une démonstration de méthode |
| Fuite de données | Performances artificiellement élevées | Variables post-examen retirées dans le job de préparation |
| Lignes supprimées pour les valeurs manquantes | Perte d'un quart des étudiants | Tester l'imputation |
| Fausses alertes (environ une alerte sur deux) | Accompagnement proposé à des étudiants qui réussissent | Ajuster le seuil de décision selon l'usage |
| Grilles d'hyperparamètres réduites | Modèles sous-exploités, en particulier le Gradient Boosting de régression | Élargir la recherche, tester XGBoost et LightGBM |

## 8. Références
- Jeu de données : [Kaggle — Student Exam Performance & Success Dataset](https://www.kaggle.com/datasets/mobeenfatimah/student-exam-performance-and-success-dataset)
- Enseignant référent : Corentin Vasseur
