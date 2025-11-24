# YouTube Sentiment Analysis

Système MLOps complet pour analyser le sentiment des commentaires YouTube.

## Structure du projet
```
youtube-sentiment-analysis/
├── data/
│   ├── raw/              # Données brutes
│   └── processed/        # Données traitées
├── models/               # Modèles entraînés (.joblib)
├── src/
│   ├── data/            # Scripts de traitement des données
│   ├── models/          # Scripts d'entraînement
│   ├── api/             # API FastAPI
│   └── utils/           # Fonctions utilitaires
├── chrome-extension/    # Extension Chrome
├── logs/                # Fichiers de log
└── venv/                # Environnement virtuel
```

## Installation
1. Créer un environnement virtuel: `python -m venv venv`
2. Activer l'environnement: `venv\Scripts\Activate.ps1` (Windows PowerShell)
3. Installer les dépendances: `pip install -r requirements.txt`

## Technologies utilisées
- **ML**: scikit-learn, pandas, numpy
- **API**: FastAPI, uvicorn
- **Frontend**: Chrome Extension (JavaScript)
- **Déploiement**: Docker, Hugging Face Spaces

## Status
- Phase 1 : Configuration environnement MLOps
- Phase 2 : Pipeline de données