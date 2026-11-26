"""Reproducible text classification and evaluation, independent of the UI."""
from pathlib import Path
import io

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA_PATH = Path(__file__).parent / "data" / "feedback.csv"
LABELS = ["negative", "neutral", "positive"]
MAX_LENGTH = 5000
MODEL_VERSION = "tfidf-vader-logreg-v2"


class SentimentFeatures(TransformerMixin, BaseEstimator):
    """Combine learned vocabulary with an external English sentiment lexicon."""

    def fit(self, texts, y=None):
        self.vectorizer_ = TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True
        ).fit(texts)
        self.analyzer_ = SentimentIntensityAnalyzer()
        return self

    def transform(self, texts):
        texts = list(texts)
        words = self.vectorizer_.transform(texts)
        scores = [self.analyzer_.polarity_scores(text) for text in texts]
        # Fixed feature scaling; the classifier learns how to use this evidence.
        lexical = np.array([[s["compound"], s["pos"], s["neg"]] for s in scores]) * 0.5
        return hstack([words, csr_matrix(lexical)], format="csr")

    def get_feature_names_out(self, input_features=None):
        return np.concatenate([self.vectorizer_.get_feature_names_out(), [
            "Lexicon: overall sentiment", "Lexicon: positive evidence", "Lexicon: negative evidence"
        ]])


def load_data(path=DATA_PATH):
    data = pd.read_csv(path, keep_default_na=False)
    if not {"text", "label", "split"}.issubset(data.columns):
        raise ValueError("Dataset needs text, label and split columns.")
    if data.empty or not data.text.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Dataset contains empty or non-text feedback.")
    if not data.label.isin(LABELS).all() or not data.split.isin(["train", "test"]).all():
        raise ValueError("Dataset contains an invalid label or split.")
    normalized = data.text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    if normalized.duplicated().any():
        raise ValueError("Duplicate feedback found; deduplicate before splitting.")
    for split in ["train", "test"]:
        if set(data.loc[data.split == split, "label"]) != set(LABELS):
            raise ValueError(f"Every label must occur in the {split} split.")
    return data


def train_model(data):
    train = data[data.split == "train"]
    model = Pipeline([
        ("features", SentimentFeatures()),
        ("classifier", LogisticRegression(C=4.0, max_iter=1000, random_state=42)),
    ])
    model.fit(train.text, train.label)
    return model


def predict(model, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter some feedback first.")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"Feedback must contain at most {MAX_LENGTH} characters.")
    features = model.named_steps["features"]
    vector = features.transform([text])
    classifier = model.named_steps["classifier"]
    probabilities = classifier.predict_proba(vector)[0]
    winner = int(np.argmax(probabilities))
    contributions = vector.toarray()[0] * classifier.coef_[winner]
    vocabulary = features.get_feature_names_out()
    indices = np.argsort(contributions)[::-1]
    return {
        "label": str(classifier.classes_[winner]) if vector.nnz else "unrecognized",
        "probabilities": dict(zip(classifier.classes_, map(float, probabilities))),
        "confidence": float(probabilities[winner]),
        "recognized": bool(vector.nnz),
        "signals": [(str(vocabulary[i]), float(contributions[i])) for i in indices if contributions[i] > 0][:6],
    }


def evaluate(model, data):
    test = data[data.split == "test"].copy()
    predictions = model.predict(test.text)
    baseline = data.loc[data.split == "train", "label"].mode().iloc[0]
    report = classification_report(test.label, predictions, labels=LABELS, output_dict=True, zero_division=0)
    test["prediction"] = predictions
    return {
        "train_rows": int((data.split == "train").sum()),
        "test_rows": len(test),
        "accuracy": float(accuracy_score(test.label, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "baseline_accuracy": float(accuracy_score(test.label, [baseline] * len(test))),
        "report": report,
        "confusion_matrix": confusion_matrix(test.label, predictions, labels=LABELS).tolist(),
        "labels": LABELS,
        "errors": test.loc[test.label != test.prediction, ["text", "label", "prediction"]].to_dict("records"),
    }


def read_batch(raw):
    if len(raw) > 2_000_000:
        raise ValueError("Upload a CSV smaller than 2 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(raw), keep_default_na=False, dtype=str)
    except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError("Could not read this file. Use a UTF-8 CSV with a text column.") from exc
    if "text" not in frame:
        raise ValueError("The CSV needs a column named text.")
    if not 1 <= len(frame) <= 1000:
        raise ValueError("Upload between 1 and 1000 feedback rows.")
    if frame.text.str.len().gt(MAX_LENGTH).any():
        raise ValueError(f"Each feedback entry must contain at most {MAX_LENGTH} characters.")
    return frame[["text"]].copy()


def analyze_batch(model, frame):
    records = []
    for text in frame.text:
        if not text.strip():
            records.append({"text": text, "sentiment": "empty", "model_probability": None})
            continue
        result = predict(model, text)
        records.append({"text": text, "sentiment": result["label"],
                        "model_probability": result["confidence"] if result["recognized"] else None})
    return pd.DataFrame(records)


def export_csv(frame):
    """Prevent uploaded text from becoming a formula when opened in a spreadsheet."""
    safe = frame.copy()
    for column in safe.select_dtypes(include=["object", "string"]):
        safe[column] = safe[column].map(
            lambda value: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value
        )
    return safe.to_csv(index=False).encode("utf-8-sig")
