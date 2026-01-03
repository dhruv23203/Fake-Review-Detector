"""
Streamlit UI for Fake Review Detector.
Simple web interface to check if a review is fake or genuine.
"""

import streamlit as st
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.predict import predict_review, load_model_and_vectorizer

# Page configuration
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🔍",
    layout="centered"
)

# Title and description
st.title("🔍 Fake Review Detector")
st.markdown("""
    This tool uses machine learning to detect whether a product review is **genuine** or **fake**.
    Enter a review below and click the button to check its authenticity.
""")

# Load model and vectorizer (cached for performance)
@st.cache_resource
def load_model():
    """Load model and vectorizer with caching."""
    try:
        model, vectorizer = load_model_and_vectorizer()
        return model, vectorizer
    except FileNotFoundError as e:
        st.error(f"Model not found. Please train the model first by running: `python src/train.py`")
        st.stop()

# Load model
try:
    model, vectorizer = load_model()
except:
    st.stop()

# Input section
st.markdown("### Enter Review Text")
review_text = st.text_area(
    "Review:",
    height=150,
    placeholder="Enter the product review text here...",
    help="Paste or type the review you want to analyze"
)

# Prediction button
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    predict_button = st.button("🔍 Check Authenticity", type="primary", use_container_width=True)

# Results section
if predict_button:
    if not review_text.strip():
        st.warning("⚠️ Please enter a review text before checking authenticity.")
    else:
        with st.spinner("Analyzing review..."):
            try:
                # Make prediction
                result = predict_review(
                    review_text,
                    model=model,
                    vectorizer=vectorizer
                )
                
                # Display results
                st.markdown("---")
                st.markdown("### 📊 Results")
                
                # Label with color coding
                if result['is_fake']:
                    st.error(f"**Label:** {result['label']} ⚠️")
                else:
                    st.success(f"**Label:** {result['label']} ✅")
                
                # Confidence score with progress bar
                confidence = result['confidence']
                st.markdown(f"**Confidence:** {confidence:.2%}")
                st.progress(confidence)
                
                # Probability breakdown
                col1, col2 = st.columns(2)
                with col1:
                    genuine_prob = 1 - result['probability'] if result['is_fake'] else result['probability']
                    st.metric("Genuine Probability", f"{genuine_prob:.2%}")
                with col2:
                    fake_prob = result['probability'] if result['is_fake'] else 1 - result['probability']
                    st.metric("Fake Probability", f"{fake_prob:.2%}")
                
                # Additional info
                with st.expander("ℹ️ About this prediction"):
                    st.markdown(f"""
                    - **Prediction:** The model classified this review as **{result['label']}**
                    - **Confidence:** {confidence:.2%} confidence in this prediction
                    - **Model:** Logistic Regression with TF-IDF features
                    - **Note:** This is a machine learning prediction and should be used as a tool to assist in review moderation, not as a definitive judgment.
                    """)
                    
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")
                st.info("Please make sure the model has been trained and is available in the 'models' directory.")

# Sidebar with information
with st.sidebar:
    st.markdown("### 📖 About")
    st.markdown("""
    This Fake Review Detector uses:
    - **Logistic Regression** classifier
    - **TF-IDF** text vectorization
    - **NLTK** for text preprocessing
    
    The model analyzes review text patterns to identify suspicious or fake reviews.
    """)
    
    st.markdown("### 🚀 How to Use")
    st.markdown("""
    1. Enter or paste a product review
    2. Click "Check Authenticity"
    3. View the prediction and confidence score
    """)
    
    st.markdown("### ⚙️ Setup")
    st.markdown("""
    To train your own model:
    ```bash
    python src/train.py
    ```
    """)

