import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
from google.colab import drive

# 1. Connexion au Google Drive
drive.mount('/content/drive')

# 2. Définition des chemins
# Attention : J'utilise le chemin "DRIVE COURS" comme dans ton code
input_path = '/content/drive/MyDrive/DRIVE COURS/MSc IA/housing.csv'
output_path = '/content/drive/MyDrive/DRIVE COURS/MSc IA/tableau_comparatif.csv'

try:
    df = pd.read_csv(input_path)
    print(f" Fichier source chargé : {input_path}")
except FileNotFoundError:
    print(f" Erreur : Impossible de trouver le fichier à : {input_path}")
    print("Vérifie l'emplacement exact (DRIVE COURS vs DRIVE CROUS ?)")

# Si le fichier est chargé, on lance le processus
if 'df' in locals():
    # 3. Sélection des variables
    features = ['housing_median_age', 'total_rooms']
    target = 'median_house_value'

    X = df[features]
    y = df[target]

    # 4. Séparation (80% train / 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Entraînement des modèles
    # Modèle 1 : Régression Linéaire
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)

    # Modèle 2 : Arbre de Décision (max_depth=5)
    tree_reg = DecisionTreeRegressor(max_depth=5, random_state=42)
    tree_reg.fit(X_train, y_train)

    # 6. Prédictions
    y_pred_lin = lin_reg.predict(X_test)
    y_pred_tree = tree_reg.predict(X_test)

    # 7. Évaluation des performances globales (RMSE et R2)
    def evaluate(name, y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return rmse, r2

    rmse_lin, r2_lin = evaluate("Régression Linéaire", y_test, y_pred_lin)
    rmse_tree, r2_tree = evaluate("Arbre de Décision", y_test, y_pred_tree)

    print(f"\n--- RÉSULTATS GLOBAUX (RMSE / R²) ---")
    print(f"Régression Linéaire -> RMSE: {rmse_lin:,.0f} $ | R²: {r2_lin:.4f}")
    print(f"Arbre de Décision   -> RMSE: {rmse_tree:,.0f} $ | R²: {r2_tree:.4f}")

    # 8. Création du tableau détaillé avec Écarts
    comparison_df = pd.DataFrame({
        'Age': X_test['housing_median_age'],
        'Rooms': X_test['total_rooms'],
        'Prix Réel': y_test,
        # Colonnes Régression Linéaire
        'Préd (Lin)': y_pred_lin,
        'Écart (Lin)': y_pred_lin - y_test,
        # Colonnes Arbre de Décision
        'Préd (Arbre)': y_pred_tree,
        'Écart (Arbre)': y_pred_tree - y_test
    })

    # 9. Sauvegarde dans le Drive
    comparison_df.to_csv(output_path, index=False)
    print(f"\n Le tableau complet a été sauvegardé ici :")
    print(f"-> {output_path}")

    # Affichage d'un aperçu
    pd.options.display.float_format = '{:,.0f}'.format
    print("\n--- APERÇU (5 premières lignes) ---")
    print(comparison_df.head(5))

    # 10. Calcul et affichage de l'ÉCART MOYEN (MAE)
    # On utilise .abs() pour transformer les écarts négatifs en positifs
    # afin de calculer la moyenne de l'erreur "brute".
    mae_lin = comparison_df['Écart (Lin)'].abs().mean()
    mae_tree = comparison_df['Écart (Arbre)'].abs().mean()

    print(f"\n--- ÉCART MOYEN DE PRÉDICTION (MAE) ---")
    print(f"En moyenne, la Régression Linéaire se trompe de : {mae_lin:,.0f} $")
    print(f"En moyenne, l'Arbre de Décision se trompe de    : {mae_tree:,.0f} $")