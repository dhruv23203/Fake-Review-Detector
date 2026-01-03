"""
Training script for Fake Review Detector.
Loads dataset, preprocesses text, and trains a Logistic Regression model.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import sys

# Add parent directory to path to import preprocess module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import clean_text, remove_stopwords, build_tfidf


def load_dataset(filepath):
    """
    Load dataset from CSV file.
    Expected columns: 'review' (text) and 'label' (0=genuine, 1=fake)
    
    Args:
        filepath (str): Path to CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Check required columns
    if 'review' not in df.columns or 'label' not in df.columns:
        raise ValueError("Dataset must contain 'review' and 'label' columns")
    
    return df


def prepare_data(df, use_stemming=False):
    """
    Clean and preprocess text data.
    
    Args:
        df (pd.DataFrame): Dataset with 'review' and 'label' columns
        use_stemming (bool): Whether to use stemming (default: False)
        
    Returns:
        tuple: (X_clean, y)
            - X_clean: List of cleaned text reviews
            - y: Labels array
    """
    print("Cleaning text data...")
    X_clean = []
    
    for idx, review in enumerate(df['review']):
        # Clean text
        cleaned = clean_text(review)
        
        # Remove stopwords (and optionally stem)
        cleaned = remove_stopwords(cleaned, use_stemming=use_stemming)
        
        X_clean.append(cleaned)
        
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(df)} reviews...")
    
    y = df['label'].values
    
    return X_clean, y


def train_model(X_train, X_test, y_train, y_test):
    """
    Train Logistic Regression model and return trained model.
    
    Args:
        X_train: Training features (TF-IDF matrix)
        X_test: Test features (TF-IDF matrix)
        y_train: Training labels
        y_test: Test labels
        
    Returns:
        sklearn.linear_model.LogisticRegression: Trained model
    """
    print("\nTraining Logistic Regression model...")
    
    # Initialize model
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        C=1.0,
        solver='lbfgs'
    )
    
    # Train model
    model.fit(X_train, y_train)
    
    # Evaluate on training set
    train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    print(f"Training Accuracy: {train_acc:.4f}")
    
    # Evaluate on test set
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    print(f"Test Accuracy: {test_acc:.4f}")
    
    return model


def main():
    """
    Main training pipeline.
    """
    # Configuration
    dataset_path = "data/reviews.csv"  # Update this path
    model_dir = "models"
    use_stemming = False  # Set to True to enable stemming
    
    # Create models directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    print("=" * 50)
    print("Fake Review Detector - Training")
    print("=" * 50)
    
    # Load dataset
    print(f"\nLoading dataset from {dataset_path}...")
    df = load_dataset(dataset_path)
    print(f"Loaded {len(df)} reviews")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Prepare data
    X_clean, y = prepare_data(df, use_stemming=use_stemming)
    
    # Split data
    print("\nSplitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Build TF-IDF features
    print("\nBuilding TF-IDF features...")
    X_train_tfidf, X_test_tfidf, vectorizer = build_tfidf(X_train, X_test)
    print(f"TF-IDF features shape: {X_train_tfidf.shape}")
    
    # Train model
    model = train_model(X_train_tfidf, X_test_tfidf, y_train, y_test)
    
    # Save model and vectorizer
    model_path = os.path.join(model_dir, "fake_review_model.joblib")
    vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.joblib")
    
    print(f"\nSaving model to {model_path}...")
    joblib.dump(model, model_path)
    
    print(f"Saving vectorizer to {vectorizer_path}...")
    joblib.dump(vectorizer, vectorizer_path)
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()

