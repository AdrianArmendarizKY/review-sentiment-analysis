# Review Sentiment Analysis

A demo that checks whether what customers write in their reviews matches the star rating they gave. It scores 500 café reviews (a practice dataset) with a pretrained language model, compares the results to the café's 4.5-star average, and takes a close look at where the model gets things wrong.

## The question

The café has a 4.5 out of 5 average across 500 reviews. Do the written reviews actually back that up?

## What it does

1. Checks the data: 500 reviews, no missing values, and an average rating of exactly 4.50 (72% of reviews are 5 stars).
2. Scores every review with a pretrained Hugging Face model (`nlptown/bert-base-multilingual-uncased-sentiment`). The model predicts 1 to 5 stars, which are grouped into negative (1-2), neutral (3), and positive (4-5).
3. Compares the model's reading of the text to the stars customers gave.
4. Studies the "false negatives": reviews rated 4 or 5 stars that the model read as negative.
5. Reads a random sample of predictions by hand to see whether they make sense.

## Findings

- **The 4.5 average holds up.** 86% of ratings are 4 or 5 stars, and the model reads about 82% of the review text as positive.
- **It catches real complaints.** Of the 30 reviews rated 1 or 2 stars, the model flagged 28 (93%) as negative, including all 12 of the 1-star reviews.
- **The model reads more negativity than the ratings show.** It called 47 reviews negative, compared to 30 with low ratings. Of the extra 19, 16 were rated 4 or 5 stars and written in warm, loyal-customer language, and the model was not confident about them. The other 3 were middling 3-star reviews.
- **Likely cause:** the model was probably trained mostly on product reviews, so phrases like "worth every penny" and "already planning my next visit" are not the positive signals it knows best.
- **Hand check:** 17 of 18 randomly sampled predictions looked right when read against the review text.

Takeaway: a pretrained model is a useful first pass, but it should be tested on your own kind of text before you trust its results.

## Tools used

Python, pandas, matplotlib, Hugging Face Transformers, PyTorch

## Project layout

- `src/explore.ipynb`: the full walkthrough, from checking the data to the conclusions
- `src/app.py`: a script that scores all the reviews and saves the results
- `data/raw/reviews.csv`: the 500 reviews (review ID, star rating, review text)
- `data/processed/reviews_with_sentiment.csv`: the same reviews with the model's predicted stars, confidence score, and sentiment band added
- `requirements.txt`: the Python packages needed to run everything

## Run it yourself

You need Python 3.11 or newer and an internet connection. The first install is a sizable download because it includes PyTorch (the CPU-only version, since no graphics card is needed).

```bash
git clone https://github.com/AdrianArmendarizKY/review-sentiment-analysis.git
cd review-sentiment-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To score the reviews again, run the script from inside the `src` folder, because it finds the data files using paths that start from there:

```bash
cd src
python app.py
```

The first run also downloads the language model from Hugging Face (several hundred megabytes). To follow the analysis step by step, open `src/explore.ipynb` in VS Code or Jupyter.
