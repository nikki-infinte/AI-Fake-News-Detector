import os
import sys
import pickle
import numpy as np

sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess_text

def load_objects():
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'model')
    model_path = os.path.join(base_dir, 'model.pkl')
    vectorizer_path = os.path.join(base_dir, 'vectorizer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        return None, None
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
        
    return model, vectorizer

def predict_news(text, model, vectorizer):
    """
    Given an input string, predicts the class (FAKE vs REAL) and confidence score.
    """
    # 1. Preprocess
    clean_text = preprocess_text(text)
    
    # 2. Vectorize
    text_tfidf = vectorizer.transform([clean_text])
    
    # 3. Predict class
    prediction = model.predict(text_tfidf)[0]
    
    # 4. Probabilities
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(text_tfidf)[0]
        classes = model.classes_
        class_idx = np.where(classes == prediction)[0][0]
        prob_score = probabilities[class_idx]
    else:
        # Fallback if probability not supported by some model type
        prob_score = 1.0
        
    return prediction, prob_score
