import joblib
from pathlib import Path

MODEL_DIR = Path("models")
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "sentiment_model.joblib"

def load_models():
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model

def predict_sentiment(text, vectorizer, model):
    text_tfidf = vectorizer.transform([text])
    prediction = model.predict(text_tfidf)[0]
    proba = model.predict_proba(text_tfidf)[0]
    
    sentiment_map = {-1: "Négatif", 0: "Neutre", 1: "Positif"}
    sentiment = sentiment_map[prediction]
    confidence = max(proba) * 100
    
    return sentiment, confidence

def main():
    print("Test du modèle de sentiment analysis\n")
    
    vectorizer, model = load_models()
    print("Modèles chargés\n")
    
    test_comments = [
        "This is amazing! I love it so much!",
        "This is terrible. I hate everything about this.",
        "It's okay, nothing special.",
        "Best video ever! Highly recommended!",
        "Worst experience of my life. Never again.",
        "Pretty average, could be better."
    ]
    
    print("TESTS SUR DES EXEMPLES\n")
    
    for comment in test_comments:
        sentiment, confidence = predict_sentiment(comment, vectorizer, model)
        print(f"Commentaire : {comment}")
        print(f"Sentiment : {sentiment} (confiance: {confidence:.1f}%)\n")
    
    print("\nMode interactif (tapez 'quit' pour quitter)\n")
    
    while True:
        user_input = input("Entrez un commentaire : ").strip()
        
        if user_input.lower() in ['quit', 'q', 'exit']:
            print("Au revoir!")
            break
        
        if not user_input:
            continue
        
        sentiment, confidence = predict_sentiment(user_input, vectorizer, model)
        print(f"Sentiment : {sentiment} (confiance: {confidence:.1f}%)\n")

if __name__ == "__main__":
    main()