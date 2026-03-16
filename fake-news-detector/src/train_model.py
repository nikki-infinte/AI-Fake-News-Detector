import pandas as pd
import os
import sys
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Ensure we can import preprocess
sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess_text

def train():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'news.csv')
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'model')
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {os.path.abspath(data_path)}. Please place news.csv there.")
        return
        
    print("Loading data...")
    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # Check for required columns
    if 'text' not in df.columns or 'label' not in df.columns:
        print(f"Available columns: {df.columns.tolist()}")
        print("CSV must contain 'text' and 'label' columns.")
        return

    print("Preprocessing text... (this may take a while)")
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    # Drop empty rows
    df = df[df['clean_text'].str.strip() != '']
    
    if len(df) == 0:
        print("No valid text data remaining after preprocessing.")
        return

    X = df['clean_text']
    y = df['label']
    
    # Check if there are enough samples and classes
    if len(df) < 2 or len(y.unique()) < 2:
        print(f"Warning: Not enough data for proper train-test split or multiple classes. Unique labels: {y.unique()}")
        print("Proceeding anyway but results may be unreliable...")
        
    try:
        # Split (stratified if possible)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, 
            stratify=y if len(y.unique()) > 1 else None
        )
    except ValueError as e:
        print(f"Failed train test split: {e}. Trying without stratify.")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Vectorizing text data...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("Training Logistic Regression Model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)
    
    print("Evaluating Model...")
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc * 100:.2f}%")
    
    try:
        print(classification_report(y_test, y_pred, zero_division=0))
    except Exception as e:
        print(f"Could not print classification report: {e}")
    
    # Save the model and vectorizer
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'model.pkl')
    vectorizer_path = os.path.join(model_dir, 'vectorizer.pkl')
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print(f"Model saved to {model_path}")
    print(f"Vectorizer saved to {vectorizer_path}")
    print("Training complete!")

if __name__ == "__main__":
    train()
