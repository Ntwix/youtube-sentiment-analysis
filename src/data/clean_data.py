"""
Script pour nettoyer les données
"""
import pandas as pd
import re
from pathlib import Path

# Chemins
RAW_DATA = Path("data/raw/reddit.csv")
PROCESSED_DATA = Path("data/processed/reddit_cleaned.csv")

def clean_text(text):
    """Nettoie le texte d'un commentaire"""
    if pd.isna(text):
        return ""
    
    # Convertir en string
    text = str(text)
    
    # Supprimer les URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Supprimer les mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Supprimer les hashtags mais garder le texte
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Supprimer les caractères spéciaux mais garder la ponctuation de base
    text = re.sub(r'[^\w\s,.!?\'"-]', '', text)
    
    # Supprimer les espaces multiples
    text = re.sub(r'\s+', ' ', text)
    
    # Supprimer les espaces en début et fin
    text = text.strip()
    
    return text

def clean_dataset():
    """Nettoie le dataset complet"""
    print(" Nettoyage des données...")
    
    # Créer le dossier processed
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    
    # Charger les données
    df = pd.read_csv(RAW_DATA)
    print(f" Données chargées : {len(df)} lignes")
    
    # Renommer les colonnes si nécessaire
    if 'clean_comment' in df.columns:
        df = df.rename(columns={'clean_comment': 'text'})
    elif 'comment' in df.columns:
        df = df.rename(columns={'comment': 'text'})
    
    # Nettoyer les textes
    print(" Nettoyage des textes...")
    df['text'] = df['text'].apply(clean_text)
    
    # Supprimer les lignes vides
    df = df[df['text'].str.len() > 0]
    
    # Supprimer les doublons
    df = df.drop_duplicates(subset=['text'])
    
    # Garder uniquement les colonnes nécessaires
    df = df[['text', 'label']]
    
    # Réinitialiser l'index
    df = df.reset_index(drop=True)
    
    print(f" Nettoyage terminé : {len(df)} lignes conservées")
    print(f"\n Distribution finale des labels :")
    print(df['label'].value_counts().sort_index())
    
    # Sauvegarder
    df.to_csv(PROCESSED_DATA, index=False)
    print(f"\n Données nettoyées sauvegardées : {PROCESSED_DATA}")
    
    return df

if __name__ == "__main__":
    clean_dataset()