# 🔍 Fake Review Detector

A machine learning project that detects fake product reviews using Natural Language Processing (NLP) and Logistic Regression classification.

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Approach](#approach)
- [Model Architecture](#model-architecture)
- [Evaluation Results](#evaluation-results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [API Documentation](#api-documentation)

## 🎯 Problem Statement

Fake reviews are a significant problem in e-commerce, misleading customers and affecting purchase decisions. This project aims to automatically classify product reviews as either **genuine** or **fake** using machine learning techniques.

## 📊 Dataset

The model expects a CSV file with the following structure:
- `review`: Text content of the review
- `label`: Binary label (0 = Genuine, 1 = Fake)

**Dataset Location:** Place your dataset at `data/reviews.csv`

**Example dataset sources:**
- Amazon product reviews
- Yelp reviews
- Custom labeled datasets

## 🔬 Approach

1. **Text Preprocessing:**
   - Convert to lowercase
   - Remove special characters and digits
   - Remove stopwords
   - Optional stemming

2. **Feature Extraction:**
   - TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
   - Unigrams and bigrams
   - Maximum 5000 features

3. **Model Training:**
   - Logistic Regression classifier
   - Train/test split (80/20)
   - Stratified sampling to maintain class balance

4. **Evaluation:**
   - Accuracy, Precision, Recall, F1-Score
   - Confusion Matrix visualization

## 🤖 Model Architecture

```
Input Review Text
    ↓
Text Cleaning & Preprocessing
    ↓
TF-IDF Vectorization
    ↓
Logistic Regression Classifier
    ↓
Output: Fake (1) or Genuine (0)
```

**Model Details:**
- **Algorithm:** Logistic Regression
- **Solver:** LBFGS
- **Max Iterations:** 1000
- **Regularization:** C=1.0
- **Features:** TF-IDF with 5000 max features, n-gram range (1,2)

## 📈 Evaluation Results

After training on your dataset, the model will output:
- **Accuracy:** Overall classification accuracy
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1-Score:** Harmonic mean of precision and recall
- **Confusion Matrix:** Visual representation of classification performance

*Note: Actual results depend on your dataset quality and size.*

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download Project

Navigate to the project directory:
```bash
cd "Fake Review Detector"
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `scikit-learn` - Machine learning library
- `matplotlib` - Plotting
- `joblib` - Model serialization
- `streamlit` - Web UI
- `fastapi` - REST API framework
- `uvicorn` - ASGI server
- `nltk` - Natural language processing

### Step 3: Download NLTK Data

The first time you run the code, NLTK will automatically download required data (punkt tokenizer and stopwords). Alternatively, you can download manually:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## 💻 Usage

### 1. Prepare Your Dataset

Create a `data` directory and place your CSV file:
```
data/
  └── reviews.csv
```

Your CSV should have columns: `review` and `label`

### 2. Train the Model

```bash
python src/train.py
```

This will:
- Load and preprocess the dataset
- Split into train/test sets
- Build TF-IDF features
- Train the Logistic Regression model
- Save model and vectorizer to `models/` directory

**Output:**
- `models/fake_review_model.joblib` - Trained model
- `models/tfidf_vectorizer.joblib` - TF-IDF vectorizer

### 3. Evaluate the Model

```bash
python src/evaluate.py
```

This will:
- Load the saved model
- Evaluate on test set
- Print metrics (accuracy, precision, recall, F1)
- Generate confusion matrix plot

### 4. Make Predictions

#### Option A: Command Line

```bash
python src/predict.py "This product is amazing! Best purchase ever!"
```

#### Option B: Python Script

```python
from src.predict import predict_review

result = predict_review("This is a great product!")
print(f"Label: {result['label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### 5. Web UI (Streamlit)

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

**Features:**
- Text input for reviews
- Real-time prediction
- Confidence scores
- Probability breakdown

### 6. REST API (FastAPI)

Start the API server:

```bash
python api.py
```

Or using uvicorn directly:

```bash
uvicorn api:app --reload
```

**API Endpoints:**

- `GET /` - API information
- `GET /health` - Health check
- `POST /predict` - Classify a review

**Example Request:**
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"review": "This product is terrible, do not buy!"}'
```

**Example Response:**
```json
{
  "label": "Genuine",
  "probability": 0.15,
  "is_fake": false,
  "confidence": 0.85
}
```

## 📁 Project Structure

```
Fake Review Detector/
│
├── src/
│   ├── preprocess.py      # Text cleaning and TF-IDF functions
│   ├── train.py           # Model training script
│   ├── evaluate.py        # Model evaluation script
│   └── predict.py         # Inference function
│
├── data/
│   └── reviews.csv        # Your dataset (create this)
│
├── models/
│   ├── fake_review_model.joblib      # Saved model (after training)
│   └── tfidf_vectorizer.joblib       # Saved vectorizer (after training)
│
├── app.py                 # Streamlit web UI
├── api.py                 # FastAPI REST API
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🔧 Configuration

You can modify these settings in the respective scripts:

**Training (`src/train.py`):**
- `dataset_path` - Path to your dataset
- `use_stemming` - Enable/disable stemming
- `max_features` - Number of TF-IDF features (in `preprocess.py`)

**Model:**
- `C` - Regularization strength (in `train.py`)
- `max_iter` - Maximum iterations for training

## 📝 Notes

- **Stemming:** Disabled by default. Set `use_stemming=True` in training and prediction scripts if you want to enable it.
- **Model Persistence:** Models are saved using `joblib` for fast loading during inference.
- **Performance:** For production use, consider:
  - Larger datasets for better accuracy
  - Hyperparameter tuning
  - Cross-validation
  - Ensemble methods

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 📄 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- scikit-learn for ML algorithms
- NLTK for NLP tools
- Streamlit and FastAPI for UI frameworks

---

**Happy Detecting! 🔍**

