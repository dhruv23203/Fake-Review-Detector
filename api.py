"""
FastAPI application for Fake Review Detector.
REST API endpoint for review classification.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.predict import predict_review, load_model_and_vectorizer

# Initialize FastAPI app
app = FastAPI(
    title="Fake Review Detector API",
    description="API for detecting fake product reviews using machine learning",
    version="1.0.0"
)

# Request model
class ReviewRequest(BaseModel):
    review: str

# Response model
class ReviewResponse(BaseModel):
    label: str
    probability: float
    is_fake: bool
    confidence: float

# Load model and vectorizer at startup
model = None
vectorizer = None

@app.on_event("startup")
async def load_model_on_startup():
    """Load model and vectorizer when API starts."""
    global model, vectorizer
    try:
        model, vectorizer = load_model_and_vectorizer()
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        print("API will fail until model is trained. Run: python src/train.py")

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Fake Review Detector API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Classify a review (requires JSON body with 'review' field)",
            "/health": "GET - Check API health status"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if model is None or vectorizer is None:
        return {
            "status": "unhealthy",
            "message": "Model not loaded. Please train the model first."
        }
    return {
        "status": "healthy",
        "message": "API is ready to process requests"
    }

@app.post("/predict", response_model=ReviewResponse)
async def predict(request: ReviewRequest):
    """
    Predict if a review is fake or genuine.
    
    Args:
        request: ReviewRequest with 'review' field containing the text
        
    Returns:
        ReviewResponse with prediction results
    """
    if model is None or vectorizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first by running: python src/train.py"
        )
    
    if not request.review or not request.review.strip():
        raise HTTPException(
            status_code=400,
            detail="Review text cannot be empty"
        )
    
    try:
        result = predict_review(
            request.review,
            model=model,
            vectorizer=vectorizer
        )
        
        return ReviewResponse(
            label=result['label'],
            probability=result['probability'],
            is_fake=result['is_fake'],
            confidence=result['confidence']
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing review: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

