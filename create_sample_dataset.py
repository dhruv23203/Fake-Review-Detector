"""
Helper script to create a sample dataset for testing.
This creates a small sample CSV file with example reviews.
"""

import pandas as pd
import os

# Sample reviews (for demonstration purposes)
sample_reviews = [
    # Genuine reviews (label = 0)
    ("This product exceeded my expectations! The quality is outstanding and it arrived quickly.", 0),
    ("I've been using this for a month now and it works perfectly. Highly recommend!", 0),
    ("Good value for money. Does what it's supposed to do. No complaints.", 0),
    ("The product is okay, nothing special but it works. Delivery was fast.", 0),
    ("I'm satisfied with my purchase. It meets my needs and the price was reasonable.", 0),
    ("Not the best quality but acceptable for the price. Would consider buying again.", 0),
    ("This is exactly what I needed. Easy to use and well-made. Five stars!", 0),
    ("Decent product, does the job. Could be better but I'm happy with it.", 0),
    
    # Fake reviews (label = 1) - often overly positive, generic, or suspicious
    ("AMAZING PRODUCT!!! BEST EVER!!! BUY NOW!!! YOU WON'T REGRET IT!!!", 1),
    ("This is the greatest product in the world. Everyone should buy this immediately.", 1),
    ("Perfect perfect perfect! Love love love! Best purchase ever made!", 1),
    ("I received this product for free in exchange for my honest review. It's amazing!", 1),
    ("This product changed my life! I can't believe how amazing it is. 10/10!", 1),
    ("Best product ever! So happy! Great quality! Fast shipping! Highly recommend!", 1),
    ("Wow! Just wow! This is incredible! Everyone needs this product right now!", 1),
    ("Perfect! Amazing! Wonderful! Best thing I've ever bought! Love it!", 1),
]

def create_sample_dataset(output_path="data/reviews.csv"):
    """
    Create a sample dataset CSV file.
    
    Args:
        output_path (str): Path where to save the CSV file
    """
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create DataFrame
    reviews = [review[0] for review in sample_reviews]
    labels = [review[1] for review in sample_reviews]
    
    df = pd.DataFrame({
        'review': reviews,
        'label': labels
    })
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Sample dataset created at: {output_path}")
    print(f"Total reviews: {len(df)}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts().sort_index())
    print(f"  - Genuine (0): {(df['label'] == 0).sum()}")
    print(f"  - Fake (1): {(df['label'] == 1).sum()}")
    print("\nNote: This is a small sample dataset for testing.")
    print("For better model performance, use a larger, real-world dataset.")

if __name__ == "__main__":
    create_sample_dataset()

