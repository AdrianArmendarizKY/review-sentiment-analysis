"""
app.py -- production inference script for the WeLoveReviews sentiment
project. Loads all reviews, scores each one with a pretrained sentiment
model, and writes the enriched result to
data/processed/reviews_with_sentiment.csv.

The exploration, false-negative analysis, and manual sanity-checking
that justify this approach live in src/explore.ipynb -- this script is
just the clean, repeatable production path.
"""

import pandas as pd
from transformers import pipeline

MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
RAW_PATH = "../data/raw/reviews.csv"
OUTPUT_PATH = "../data/processed/reviews_with_sentiment.csv"


def band_from_stars(stars: int) -> str:
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


def main():
    df = pd.read_csv(RAW_PATH)

    sentiment_model = pipeline("sentiment-analysis", model=MODEL_NAME)
    results = sentiment_model(df["review_text"].tolist(), truncation=True)

    df["predicted_stars"] = [int(r["label"][0]) for r in results]
    df["predicted_score"] = [r["score"] for r in results]
    df["sentiment_band"] = df["predicted_stars"].apply(band_from_stars)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} scored reviews to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()