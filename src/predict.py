"""
Inference script for Fake Review Detector.
Predicts whether a review is fake or genuine.
"""

import joblib
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import clean_text, remove_stopwords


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
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Vectorizer not found at {vectorizer_path}. Please train the model first.")
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    return model, vectorizer


def predict_review(text, model=None, vectorizer=None, model_dir="models", use_stemming=False):
    """
    Predict if a review is fake or genuine.
    
    Args:
        text (str): Review text to classify
        model: Pre-loaded model (optional, will load if None)
        vectorizer: Pre-loaded vectorizer (optional, will load if None)
        model_dir (str): Directory containing saved model files
        use_stemming (bool): Whether to use stemming (must match training setting)
        
    Returns:
        dict: {
            'label': 'Fake' or 'Genuine',
            'probability': float (confidence score),
            'is_fake': bool
        }
    """
    # Load model and vectorizer if not provided
    if model is None or vectorizer is None:
        model, vectorizer = load_model_and_vectorizer(model_dir)
    
    # Preprocess text (same as training)
    cleaned = clean_text(text)
    cleaned = remove_stopwords(cleaned, use_stemming=use_stemming)
    
    # Transform text to TF-IDF
    text_tfidf = vectorizer.transform([cleaned])
    
    # Predict
    prediction = model.predict(text_tfidf)[0]
    probability = model.predict_proba(text_tfidf)[0]
    
    # Get probability of fake class (class 1)
    fake_probability = probability[1]
    
    # Determine label
    label = "Fake" if prediction == 1 else "Genuine"
    
    return {
        'label': label,
        'probability': float(fake_probability) if prediction == 1 else float(probability[0]),
        'is_fake': bool(prediction == 1),
        'confidence': float(max(probability))
    }


if __name__ == "__main__":
    # Example usage
    if len(sys.argv) > 1:
        review_text = " ".join(sys.argv[1:])
    else:
        review_text = "This product is amazing! I love it so much. Best purchase ever!"
    
    print("=" * 50)
    print("Fake Review Detector - Prediction")
    print("=" * 50)
    print(f"\nReview: {review_text}\n")
    
    try:
        result = predict_review(review_text)
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Fake Probability: {result['probability']:.4f}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the model first by running: python src/train.py")

