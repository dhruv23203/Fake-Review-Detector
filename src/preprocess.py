"""
Text preprocessing module for Fake Review Detector.
Handles text cleaning, stopword removal, and TF-IDF vectorization.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Initialize stemmer
stemmer = PorterStemmer()

# Get stopwords
stop_words = set(stopwords.words('english'))


def clean_text(text):
    """
    Clean text by removing special characters, converting to lowercase,
    and removing extra whitespace.
    
    Args:
        text (str): Raw text input
        
    Returns:
        str: Cleaned text
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits, keep only letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def remove_stopwords(text, use_stemming=False):
    """
    Remove stopwords from text and optionally apply stemming.
    
    Args:
        text (str): Cleaned text
        use_stemming (bool): Whether to apply stemming (default: False)
        
    Returns:
        str: Text with stopwords removed
    """
    if not text:
        return ""
    
    # Tokenize
    words = text.split()
    
    # Remove stopwords
    words = [word for word in words if word not in stop_words]
    
    # Optional stemming
    if use_stemming:
        words = [stemmer.stem(word) for word in words]
    
    # Join back
    return ' '.join(words)


def build_tfidf(X_train, X_test, max_features=5000, ngram_range=(1, 2)):
    """
    Build TF-IDF vectorizer and transform training and test data.
    
    Args:
        X_train (list or array): Training text data
        X_test (list or array): Test text data
        max_features (int): Maximum number of features (default: 5000)
        ngram_range (tuple): N-gram range (default: (1, 2) for unigrams and bigrams)
        
    Returns:
        tuple: (X_train_tfidf, X_test_tfidf, vectorizer)
            - X_train_tfidf: TF-IDF transformed training data
            - X_test_tfidf: TF-IDF transformed test data
            - vectorizer: Fitted TfidfVectorizer object
    """
    # Initialize TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.95,
        stop_words='english'
    )
    
    # Fit and transform training data
    X_train_tfidf = vectorizer.fit_transform(X_train)
    
    # Transform test data
    X_test_tfidf = vectorizer.transform(X_test)
    
    return X_train_tfidf, X_test_tfidf, vectorizer

