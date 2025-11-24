"""
Script pour entraîner le modèle de sentiment analysis
"""
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import time

# Chemins
DATA_PATH = Path("data/processed/reddit_cleaned.csv")
MODEL_DIR = Path("models")
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "sentiment_model.joblib"

def load_data():
    """Charge les données nettoyées"""
    print(" Chargement des données...")
    df = pd.read_csv(DATA_PATH)
    print(f" {len(df)} commentaires chargés")
    return df

def split_data(df, test_size=0.2, random_state=42):
    """Split train/test"""
    print(f"\n Création du split train/test ({int((1-test_size)*100)}%/{int(test_size*100)}%)...")
    
    X = df['text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Garde la même proportion de labels
    )
    
    print(f"   Train set : {len(X_train)} commentaires")
    print(f"   Test set  : {len(X_test)} commentaires")
    
    return X_train, X_test, y_train, y_test

def train_vectorizer(X_train):
    """Entraîne le vectoriseur TF-IDF"""
    print("\n Entraînement du TF-IDF Vectorizer...")
    
    vectorizer = TfidfVectorizer(
        max_features=5000,      # Top 5000 mots les plus importants
        ngram_range=(1, 2),     # Unigrammes et bigrammes
        min_df=2,               # Ignore les mots qui apparaissent < 2 fois
        max_df=0.9,             # Ignore les mots trop fréquents
        strip_accents='unicode',
        lowercase=True
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    
    print(f" Vocabulaire créé : {len(vectorizer.vocabulary_)} mots")
    print(f"   Matrice TF-IDF : {X_train_tfidf.shape}")
    
    return vectorizer, X_train_tfidf

def train_model(X_train_tfidf, y_train):
    """Entraîne le modèle de Logistic Regression"""
    print("\n Entraînement du modèle Logistic Regression...")
    
    start_time = time.time()
    
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        C=1.0,                  # Régularisation
        solver='lbfgs',
        multi_class='multinomial',
        n_jobs=-1               # Utilise tous les CPU
    )
    
    model.fit(X_train_tfidf, y_train)
    
    training_time = time.time() - start_time
    
    print(f" Modèle entraîné en {training_time:.2f} secondes")
    
    return model

def evaluate_model(model, vectorizer, X_test, y_test):
    """Évalue le modèle sur le test set"""
    print("\n Évaluation du modèle sur le test set...")
    
    # Vectoriser les données de test
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Prédictions
    start_time = time.time()
    y_pred = model.predict(X_test_tfidf)
    inference_time = time.time() - start_time
    
    # Métriques
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print(f" RÉSULTATS")
    print(f"{'='*60}")
    print(f"Accuracy globale : {accuracy*100:.2f}%")
    print(f"Temps d'inférence : {inference_time:.4f}s pour {len(X_test)} commentaires")
    print(f"Vitesse : {len(X_test)/inference_time:.0f} commentaires/seconde")
    
    # Classification report
    print(f"\n Rapport de classification détaillé :")
    print("\nLabel mapping : -1=Négatif, 0=Neutre, 1=Positif\n")
    print(classification_report(y_test, y_pred, target_names=['Négatif', 'Neutre', 'Positif']))
    
    # Matrice de confusion
    print(f"\n Matrice de confusion :")
    cm = confusion_matrix(y_test, y_pred, labels=[-1, 0, 1])
    print(f"\n              Prédit")
    print(f"         Nég   Neu   Pos")
    print(f"    Nég {cm[0][0]:4d} {cm[0][1]:5d} {cm[0][2]:5d}")
    print(f"Réel Neu {cm[1][0]:4d} {cm[1][1]:5d} {cm[1][2]:5d}")
    print(f"    Pos {cm[2][0]:4d} {cm[2][1]:5d} {cm[2][2]:5d}")
    
    return accuracy

def save_models(vectorizer, model):
    """Sauvegarde le vectorizer et le modèle"""
    print(f"\n Sauvegarde des modèles...")
    
    # Créer le dossier models
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Sauvegarder
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(model, MODEL_PATH)
    
    print(f" Vectorizer sauvegardé : {VECTORIZER_PATH}")
    print(f" Modèle sauvegardé : {MODEL_PATH}")

def main():
    """Pipeline complet d'entraînement"""
    print("PIPELINE D'ENTRAÎNEMENT DU MODÈLE")
    print("="*60)
    
    # 1. Charger les données
    df = load_data()
    
    # 2. Split train/test
    X_train, X_test, y_train, y_test = split_data(df)
    
    # 3. Entraîner le vectorizer
    vectorizer, X_train_tfidf = train_vectorizer(X_train)
    
    # 4. Entraîner le modèle
    model = train_model(X_train_tfidf, y_train)
    
    # 5. Évaluer le modèle
    accuracy = evaluate_model(model, vectorizer, X_test, y_test)
    
    # 6. Sauvegarder si accuracy > 80%
    if accuracy >= 0.80:
        save_models(vectorizer, model)
        print(f"\n SUCCÈS : Modèle entraîné avec {accuracy*100:.2f}% d'accuracy !")
    else:
        print(f"\nAccuracy trop faible ({accuracy*100:.2f}%). Réentraînement recommandé.")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()