"""Development regressions, not an independent estimate of model accuracy."""
import pytest

from sentiment import analyze_batch, load_data, predict, train_model
import pandas as pd


@pytest.fixture(scope="module")
def model():
    return train_model(load_data())


@pytest.mark.parametrize("text,expected", [
    ("the teacher was a delight when he was explaining the modules", "positive"),
    ("The lecturer was delightful and inspiring.", "positive"),
    ("I loved the way she explained the modules.", "positive"),
    ("The seminar was wonderful.", "positive"),
    ("The teacher was awful when explaining the modules.", "negative"),
    ("The seminar was dreadful.", "negative"),
    ("The teacher was not helpful.", "negative"),
    ("The class meets on Monday.", "neutral"),
])
def test_language_regressions(model, text, expected):
    assert predict(model, text)["label"] == expected
    batch = analyze_batch(model, pd.DataFrame({"text": [text]}))
    assert batch.iloc[0].sentiment == expected


def test_lexicon_recognizes_words_outside_training_vocabulary(model):
    features = model.named_steps["features"]
    assert "delight" not in features.vectorizer_.vocabulary_
    result = predict(model, "delight")
    assert result["label"] == "positive"
    assert any(name.startswith("Lexicon:") for name, value in result["signals"])
