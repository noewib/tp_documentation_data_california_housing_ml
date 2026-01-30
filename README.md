# 🏠 Prédiction Immobilière - California Housing (EPSI)

> **Projet de Machine Learning & Standardisation de Documentation** > Ce projet vise à prédire le prix médian des logements en Californie tout en appliquant des standards industriels de transparence (Data & Model Cards).

---

## 📊 Documentation & Transparence
Conformément aux exigences de livraison, ce dépôt contient une documentation structurée pour assurer la reproductibilité et l'éthique du modèle :

* **[Data Card](datacard.yaml)** : Analyse approfondie du dataset (20 640 observations), traitement des valeurs manquantes et identification des biais.
* **[Model Card](model_card.yaml)** : Fiche technique de l'Arbre de Décision (hyperparamètres, limites et usage prévu).
* **[Rapport Complet (PDF)](RAPPORT_DOCUMENTATION___DJAMEL___NOE.pdf)** : Analyse détaillée de la méthodologie et des résultats.

---

## ⚙️ Pipeline Technique
Le flux de travail est divisé en quatre étapes clés :

1.  **Exploration (EDA)** : Analyse statistique et visualisation des corrélations (via Heatmap).
2.  **Preprocessing** : Nettoyage via le script `Processing.py`.
3.  **Modélisation** : Comparaison entre Régression Linéaire et Arbre de Décision.
4.  **Évaluation** : Analyse des performances via la MAE (Mean Absolute Error).

---

## 🚀 Notebooks (Google Colab)
Les travaux de recherche et d'entraînement sont accessibles ici :

| Composant | Lien |
| :--- | :--- |
| **Analyse Statistique & EDA** | [Ouvrir sur Colab](https://colab.research.google.com/drive/1KYVounWEsT73IX1SFoPKLtUOhmAsV8Ne?usp=sharing) |
| **Entraînement & Évaluation** | [Ouvrir sur Colab](https://colab.research.google.com/drive/1J5gKNnn97mwXIJ7PirCp5GEMUcUbzi9-?usp=sharing) |

---

## 📈 Comparaison des Performances
L'étude s'est concentrée sur les variables `housing_median_age` et `total_rooms`.

### Résultats obtenus :
* **Régression Linéaire** : MAE de **87 736 $**
* **Arbre de Décision** : MAE de **85 399 $**

### Analyse critique :
L'Arbre de Décision obtient de meilleurs résultats, mais le score $R^2$ global reste perfectible. L'analyse montre que la variable `median_income` (revenu médian) présente une corrélation de **0.69** avec le prix, ce qui en fait le levier principal pour une future version 2.0.

---

## 📂 Structure des fichiers
```text
├── housing.csv             # Dataset brut
├── Processing.py           # Script de nettoyage
├── datacard.yaml           # Documentation du dataset
├── model_card.yaml         # Documentation du modèle
├── README.md               # Présentation du projet
└── RAPPORT_DOCUMENTATION.pdf # Rapport d'analyse final
