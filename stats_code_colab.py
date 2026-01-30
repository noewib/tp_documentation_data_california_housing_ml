import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from google.colab import drive

# 1. Connexion au Drive
drive.mount('/content/drive')

# 2. Chargement des données
file_path = '/content/drive/MyDrive/DRIVE COURS/MSc IA/housing.csv'

try:
    df = pd.read_csv(file_path)
    print("Données chargées pour l'analyse exploratoire.")
except FileNotFoundError:
    print(f"Erreur : Fichier introuvable à {file_path}")

if 'df' in locals():
    # --- A. ANALYSE DESCRIPTIVE ---
    print("\n--- 1. Résumé Statistique (Describe) ---")
    # On affiche les stats pour les variables qui nous intéressent + la cible
    cols_to_analyze = ['housing_median_age', 'total_rooms', 'median_house_value']
    print(df[cols_to_analyze].describe())

    # --- B. CORRELATIONS ---
    print("\n--- 2. Matrice de Corrélation ---")
    # Calcul de la corrélation sur toutes les colonnes numériques
    # Cela permet de voir si d'autres variables (comme le revenu) seraient meilleures
    corr_matrix = df.corr(numeric_only=True)

    # Affichage des corrélations avec le prix (triées)
    print("Corrélation avec le prix (median_house_value) :")
    print(corr_matrix['median_house_value'].sort_values(ascending=False))

    # --- C. GENERATION DE LA HEATMAP ---
    plt.figure(figsize=(10, 8))
    
    # Création de la Heatmap
    # annot=True affiche les chiffres dans les cases
    # cmap='coolwarm' met en rouge les fortes corrélations positives et en bleu les négatives
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
    
    plt.title('Heatmap des Corrélations - California Housing')
    
    # Sauvegarde de l'image pour le rapport
    img_path = '/content/drive/MyDrive/DRIVE COURS/MSc IA/heatmap_correlation.png'
    plt.savefig(img_path)
    print(f"\n Graphique sauvegardé sous : {img_path}")
    
    # Affichage dans le notebook
    plt.show()