"""Transcript metrics and the bundled debate-topic classifier."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from textblob import TextBlob

MODELS_DIR = Path(__file__).resolve().parents[1] / "data" / "models"
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
FILLERS = re.compile(
    r"\b(um+|uh+|er+|ah+|like|you\s+know|kind\s+of|sort\s+of|so|actually|literally|basically)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=2)
def _load_model(name):
    path = MODELS_DIR / name
    return joblib.load(path) if path.is_file() else None


def detect_fillers(text):
    return Counter(" ".join(hit.lower().split()) for hit in FILLERS.findall(text))


def sentiment_analysis(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return "positive"
    if polarity < -0.1:
        return "negative"
    return "neutral"


def predict_topic(text):
    model = _load_model("topic_model.pkl")
    if model is None or not model.named_steps["tfidf"].transform([text]).nnz:
        return "N/A"
    scores = model.predict_proba([text])[0]
    best = scores.argmax()
    # With many overlapping debate labels, weak matches are common on general speeches.
    return str(model.classes_[best]) if scores[best] >= 0.15 else "N/A"


def predict_role(text, num_questions=0):
    model = _load_model("role_classifier.pkl")
    return str(model.predict([[text, num_questions]])[0]) if model is not None else "N/A"


def summarize_stats(text, duration=None, num_questions=0):
    words = WORDS.findall(text)
    content = WORDS.findall(FILLERS.sub(" ", text.lower()))
    terms = Counter(
        w for w in content if len(w) > 2 and w.isalpha() and w not in ENGLISH_STOP_WORDS
    )
    return {
        "word_count": len(words),
        "wpm": round(len(words) * 60 / duration, 2) if duration and duration > 0 else None,
        "fillers": dict(detect_fillers(text)),
        "sentiment": sentiment_analysis(text),
        "keywords": [word for word, _ in terms.most_common(5)],
        "topic": predict_topic(text),
        "role": predict_role(text, num_questions),
    }
