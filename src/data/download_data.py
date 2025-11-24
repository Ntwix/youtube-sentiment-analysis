"""
Script pour télécharger le dataset Reddit Sentiment Analysis
"""
import pandas as pd
import requests
import os
from pathlib import Path

# URL du dataset
DATASET_URL = "https://raw.githubusercontent.com/Himanshu-1703/reddit-sentiment-analysis/refs/heads/main/data/reddit.csv"

# Chemins
DATA_DIR = Path("data/raw")
OUTPUT_FILE = DATA_DIR / "reddit.csv"

def download_dataset():
    """Télécharge le dataset depuis GitHub"""
    print("Téléchargement du dataset...")
    
    # Créer le dossier si nécessaire
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    try:
        # Télécharger le fichier
        response = requests.get(DATASET_URL, timeout=30)
        response.raise_for_status()
        
        # Sauvegarder
        with open(OUTPUT_FILE, 'wb') as f:
            f.write(response.content)
        
        print(f" Dataset téléchargé : {OUTPUT_FILE}")
        
        # Charger et afficher les statistiques
        df = pd.read_csv(OUTPUT_FILE)
        print(f"\n Statistiques du dataset :")
        print(f"   - Nombre total de commentaires : {len(df)}")
        print(f"   - Colonnes : {list(df.columns)}")
        
        # Renommer les colonnes pour standardiser
        if 'clean_comment' in df.columns:
            df = df.rename(columns={'clean_comment': 'text'})
        if 'category' in df.columns:
            df = df.rename(columns={'category': 'label'})
        
        # Convertir les labels en -1, 0, 1
        if df['label'].dtype == 'object':
            # Mapper les catégories textuelles vers des nombres
            label_map = {
                'negative': -1,
                'neutral': 0,
                'positive': 1,
                -1: -1,
                0: 0,
                1: 1
            }
            df['label'] = df['label'].map(label_map)
        
        # Sauvegarder avec les nouvelles colonnes
        df.to_csv(OUTPUT_FILE, index=False)
        
        print(f"\n Distribution des labels :")
        print(df['label'].value_counts().sort_index())
        print(f"\n   -1 = Négatif")
        print(f"    0 = Neutre")
        print(f"    1 = Positif")
        
        return df
        
    except Exception as e:
        print(f" Erreur lors du téléchargement : {e}")
        return None

if __name__ == "__main__":
    download_dataset()