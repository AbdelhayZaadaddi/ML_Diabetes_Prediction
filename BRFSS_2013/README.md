# Prédiction du diabète — BRFSS 2013

Prédire si une personne est diabétique à partir de ses réponses à l'enquête de santé américaine BRFSS 2013 (491 773 personnes, 336 colonnes).

## Ordre des notebooks

| # | Notebook | Contenu |
|---|---|---|
| 1 | [Cleaning_2013](Cleaning_2013.ipynb) | Premier nettoyage (3 variables) |
| 2 | [BRFSS_2013_EDA](BRFSS_2013_EDA.ipynb) | Analyse exploratoire de ces 3 variables |
| 3 | [data_preparation_2013](data_preparation_2013.ipynb) | Préparation complète (28 variables) pour les modèles |
| 4 | [modeling_2013_step_1](modeling_2013_step_1.ipynb) | Séparation train / test et prétraitement |
| 5 | [modeling_2013_step_2](modeling_2013_step_2.ipynb) | Comparaison des 5 modèles |
| 6 | [modeling_2013_step_3](modeling_2013_step_3.ipynb) | Déséquilibre des classes |
| 7 | [modeling_2013_step_4](modeling_2013_step_4.ipynb) | Recherche des meilleurs réglages |
| 8 | [modeling_2013_step_5](modeling_2013_step_5.ipynb) | Évaluation finale sur le test |
| 9 | [modeling_2013_step_6](modeling_2013_step_6.ipynb) | Analyse des erreurs par groupe |
| 10 | [modeling_2013_step_7](modeling_2013_step_7.ipynb) | Variables les plus utiles |
| 11 | [modeling_2013_step_8](modeling_2013_step_8.ipynb) | Sauvegarde du modèle |

Paquets nécessaires : `pip install pandas matplotlib scikit-learn==1.9.0 imbalanced-learn`

Le fichier brut et `diabetes_clean_2013.csv` ne sont pas dans Git. Il faut télécharger les [données 2013](https://www.kaggle.com/datasets/cdc/behavioral-risk-factor-surveillance-system/data), changer la variable `fichier` dans `data_preparation_2013.ipynb`, puis exécuter ce notebook avant les étapes de modélisation.

## Données

- **Cible :** diabète oui / non. Les prédiabétiques et le diabète de grossesse sont exclus, comme en 2014.
- **Après préparation :** 477 725 personnes, 28 variables, 13,05 % de diabétiques.
- L'enquête 2013 contient la tension et le cholestérol, absents en 2014.

## Comparaison des modèles (validation croisée)

| Modèle | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|
| **HistGradientBoosting** | 0,811 | 0,448 | **0,848** |
| Random Forest | 0,807 | 0,444 | 0,846 |
| Logistic Regression | 0,786 | 0,448 | 0,842 |
| Decision Tree | 0,794 | 0,433 | 0,834 |
| Baseline (Dummy Classifier) | 0,000 | 0,000 | 0,500 |

![Comparaison des modèles](images/comparaison_modeles.png)

Avec les 3 variables du premier nettoyage, HistGradientBoosting atteint un ROC-AUC de 0,776.

## Résultat final sur le test

HistGradientBoosting : recall 0,812, precision 0,309, F1 0,448, ROC-AUC 0,849.

Le modèle trouve environ 81 % des diabétiques, mais seulement 31 % des personnes signalées le sont vraiment.

![Évaluation du modèle final](images/evaluation_modele_final.png)

Les variables les plus utiles sont la santé générale, l'âge et l'IMC, puis la tension et le cholestérol.

![Variables les plus utiles](images/importance_variables.png)

## Limites

- Le modèle trouve seulement 45 % des diabétiques de 18 à 44 ans, et 54 % de ceux qui ont un IMC sous 25.
- Les réponses sont déclarées par téléphone et peuvent être fausses ou incomplètes.
- Les scores ne sont pas directement comparables à ceux de 2012 et 2015, qui comptent aussi les prédiabétiques.

Projet étudiant : ce modèle n'est pas un outil de diagnostic médical.
