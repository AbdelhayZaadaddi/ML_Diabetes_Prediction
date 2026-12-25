# Prédiction du diabète — BRFSS 2014

Prédire si une personne est diabétique à partir de ses réponses à l'enquête de santé américaine BRFSS 2014 (464 664 personnes, 279 colonnes).

## Ordre des notebooks

| # | Notebook | Contenu |
|---|---|---|
| 1 | [data_preparation_2014](data_preparation_2014.ipynb) | Nettoyage des données |
| 2 | [EDA_2014/EDA_BRFSS_2014](EDA_2014/EDA_BRFSS_2014.ipynb) | Analyse exploratoire |
| 3 | [modeling_2014_step_1](modeling_2014_step_1.ipynb) | Séparation train / test et prétraitement |
| 4 | [modeling_2014_step_2](modeling_2014_step_2.ipynb) | Comparaison des 5 modèles |
| 5 | [modeling_2014_step_3](modeling_2014_step_3.ipynb) | Déséquilibre des classes |
| 6 | [modeling_2014_step_4](modeling_2014_step_4.ipynb) | Recherche des meilleurs réglages |
| 7 | [modeling_2014_step_5](modeling_2014_step_5.ipynb) | Évaluation finale sur le test |
| 8 | [modeling_2014_step_6](modeling_2014_step_6.ipynb) | Variables les plus utiles |
| 9 | [modeling_2014_step_7](modeling_2014_step_7.ipynb) | Sauvegarde du modèle |

Paquets nécessaires : `pip install pandas matplotlib seaborn scikit-learn==1.9.0 imbalanced-learn`

Les fichiers CSV ne sont pas dans Git. Il faut télécharger les [données 2014 du CDC](https://www.cdc.gov/brfss/annual_data/annual_2014.html), les enregistrer en `2014.csv`, puis changer la variable `fichier` dans les deux premiers notebooks.

## Données

- **Cible :** diabète oui / non. Les prédiabétiques et le diabète de grossesse sont exclus.
- **Après nettoyage :** 451 933 personnes, 23 variables, 13,5 % de diabétiques.
- L'enquête 2014 ne contient ni la tension, ni le cholestérol, ni les fruits et légumes.

## Comparaison des modèles (validation croisée)

| Modèle | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|
| **HistGradientBoosting** | 0,790 | 0,433 | **0,827** |
| Random Forest | 0,788 | 0,431 | 0,825 |
| Logistic Regression | 0,748 | 0,432 | 0,819 |
| Decision Tree | 0,779 | 0,420 | 0,813 |
| Baseline (Dummy Classifier) | 0,000 | 0,000 | 0,500 |

![Comparaison des modèles](images/comparaison_modeles.png)

## Résultat final sur le test

HistGradientBoosting : recall 0,796, precision 0,298, F1 0,433, ROC-AUC 0,830.

Le modèle trouve environ 80 % des diabétiques, mais seulement 30 % des personnes signalées le sont vraiment.

![Évaluation du modèle final](images/evaluation_modele_final.png)

Les variables les plus utiles sont l'âge, la santé générale et l'IMC.

Projet étudiant : ce modèle n'est pas un outil de diagnostic médical.
