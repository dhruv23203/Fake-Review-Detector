"""
Evaluation script for Fake Review Detector.
Loads saved model and evaluates performance with metrics and confusion matrix.
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import seaborn as sns

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import clean_text, remove_stopwords, build_tfidf
from sklearn.model_selection import train_test_split


def load_model_and_vectorizer(model_dir="models"):
    """
    Load saved model and vectorizer.
    
    Args:
        model_dir (str): Directory containing saved model files
        
    Returns:
        tuple: (model, vectorizer)
    """
    model_path = os.path.join(model_dir, "fake_review_model.joblib")
    vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.joblib")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Vectorizer not found at {vectorizer_path}")
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    return model, vectorizer


def evaluate_model(model, vectorizer, X_test, y_test):
    """
    Evaluate model and print metrics.
    
    Args:
        model: Trained model
        vectorizer: Fitted TF-IDF vectorizer
        X_test: Test text data
        y_test: Test labels
    """
    # Transform test data
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Make predictions
    y_pred = model.predict(X_test_tfidf)
    y_pred_proba = model.predict_proba(X_test_tfidf)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Print metrics
    print("\n" + "=" * 50)
    print("Model Evaluation Metrics")
    print("=" * 50)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\n" + "-" * 50)
    print("Classification Report:")
    print("-" * 50)
    print(classification_report(y_test, y_pred, target_names=['Genuine', 'Fake']))
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }


def plot_confusion_matrix(y_true, y_pred, save_path="confusion_matrix.png"):
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Genuine', 'Fake'],
        yticklabels=['Genuine', 'Fake']
    )
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved to {save_path}")
    plt.show()


def main():
    """
    Main evaluation pipeline.
    """
    # Configuration
    dataset_path = "data/reviews.csv"  # Update this path
    model_dir = "models"
    use_stemming = False  # Must match training setting
    
    print("=" * 50)
    print("Fake Review Detector - Evaluation")
    print("=" * 50)
    
    # Load model and vectorizer
    print(f"\nLoading model from {model_dir}...")
    model, vectorizer = load_model_and_vectorizer(model_dir)
    print("Model and vectorizer loaded successfully!")
    
    # Load and prepare test data
    print(f"\nLoading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    # Prepare data (same preprocessing as training)
    print("Preprocessing test data...")
    X_clean = []
    for review in df['review']:
        cleaned = clean_text(review)
        cleaned = remove_stopwords(cleaned, use_stemming=use_stemming)
        X_clean.append(cleaned)
    
    y = df['label'].values
    
    # Split data (use same random_state as training for consistency)
    # In practice, you'd use a held-out test set
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Evaluate model
    results = evaluate_model(model, vectorizer, X_test, y_test)
    
    print("\n" + "=" * 50)
    print("Evaluation completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()

