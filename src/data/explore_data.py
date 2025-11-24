"""
Script pour l'analyse exploratoire des données
"""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Chemin des données
DATA_PATH = Path("data/processed/reddit_cleaned.csv")

def explore_dataset():
    """Analyse exploratoire du dataset"""
    print(" Analyse exploratoire des données...\n")
    
    # Charger les données
    df = pd.read_csv(DATA_PATH)
    
    # Informations générales
    print("=" * 50)
    print(" INFORMATIONS GÉNÉRALES")
    print("=" * 50)
    print(f"Nombre total de commentaires : {len(df)}")
    print(f"Nombre de colonnes : {len(df.columns)}")
    print(f"Colonnes : {list(df.columns)}")
    
    # Distribution des labels
    print("\n" + "=" * 50)
    print(" DISTRIBUTION DES SENTIMENTS")
    print("=" * 50)
    label_counts = df['label'].value_counts().sort_index()
    for label, count in label_counts.items():
        sentiment = {-1: "Négatif", 0: "Neutre", 1: "Positif"}[label]
        percentage = (count / len(df)) * 100
        print(f"{sentiment:8} (label={label:2}) : {count:5} ({percentage:5.2f}%)")
    
    # Statistiques sur la longueur des textes
    print("\n" + "=" * 50)
    print(" STATISTIQUES SUR LA LONGUEUR DES TEXTES")
    print("=" * 50)
    df['text_length'] = df['text'].str.len()
    df['word_count'] = df['text'].str.split().str.len()
    
    print(f"Longueur minimale : {df['text_length'].min()} caractères")
    print(f"Longueur maximale : {df['text_length'].max()} caractères")
    print(f"Longueur moyenne : {df['text_length'].mean():.2f} caractères")
    print(f"Longueur médiane : {df['text_length'].median():.2f} caractères")
    
    print(f"\nNombre de mots minimal : {df['word_count'].min()}")
    print(f"Nombre de mots maximal : {df['word_count'].max()}")
    print(f"Nombre de mots moyen : {df['word_count'].mean():.2f}")
    
    # Exemples de commentaires par sentiment
    print("\n" + "=" * 50)
    print("EXEMPLES DE COMMENTAIRES")
    print("=" * 50)
    
    for label in [-1, 0, 1]:
        sentiment = {-1: "Négatif", 0: "Neutre", 1: "Positif"}[label]
        sample = df[df['label'] == label].sample(n=2, random_state=42)
        print(f"\n{sentiment} :")
        for idx, row in sample.iterrows():
            print(f"  - {row['text'][:100]}...")
    
    # Vérification du déséquilibre
    print("\n" + "=" * 50)
    print("  ÉQUILIBRE DES CLASSES")
    print("=" * 50)
    max_count = label_counts.max()
    min_count = label_counts.min()
    ratio = max_count / min_count
    
    if ratio > 2:
        print(f"  ATTENTION : Déséquilibre détecté (ratio {ratio:.2f}:1)")
        print("   Considérez l'utilisation de techniques de rééquilibrage")
    else:
        print(f" Classes relativement équilibrées (ratio {ratio:.2f}:1)")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    explore_dataset()