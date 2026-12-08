"""Fit the transcript classifiers using the prepared train/test split."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from textblob import TextBlob


def sentiment_label(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return "positive"
    return "negative" if polarity < -0.1 else "neutral"


def labeled_rows(path, target):
    frame = pd.read_csv(path).dropna(subset=["text"])
    if target == "sentiment":
        frame[target] = frame["text"].map(sentiment_label)
    return frame.dropna(subset=[target])


def train_model(target, directory):
    train = labeled_rows(directory / "train.csv", target)
    test = labeled_rows(directory / "test.csv", target)
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
            ("clf", LogisticRegression(max_iter=200, random_state=42)),
        ]
    )
    model.fit(train["text"], train[target])
    print(classification_report(test[target], model.predict(test["text"]), zero_division=0))
    destination = directory / "models" / f"{target}_model.pkl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        joblib.dump(model, temp_path)
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {destination}")


def main(target):
    parser = argparse.ArgumentParser(description=f"Train the {target} classifier.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    train_model(target, parser.parse_args().data_dir)
