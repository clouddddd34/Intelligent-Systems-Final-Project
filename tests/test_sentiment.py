import io

import pandas as pd
import pytest

from sentiment import (LABELS, analyze_batch, evaluate, export_csv, load_data,
                       predict, read_batch, train_model)


@pytest.fixture(scope="module")
def trained():
    data = load_data()
    return data, train_model(data)


def test_no_test_vocabulary_leakage():
    data = pd.DataFrame({"text": ["great lesson", "bad lesson", "class monday", "uniquetesttoken"],
                         "label": ["positive", "negative", "neutral", "neutral"],
                         "split": ["train", "train", "train", "test"]})
    model = train_model(data)
    assert "uniquetesttoken" not in model.named_steps["features"].vectorizer_.vocabulary_


def test_probabilities_and_unrecognized_input(trained):
    _, model = trained
    result = predict(model, "The excellent teacher is helpful")
    assert result["label"] in LABELS
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert predict(model, "qzxvplm") ["label"] == "unrecognized"
    with pytest.raises(ValueError):
        predict(model, "   ")
    with pytest.raises(ValueError):
        predict(model, "a" * 5001)


def test_evaluation_accounts_for_all_test_rows(trained):
    data, model = trained
    result = evaluate(model, data)
    assert result["test_rows"] == 30
    assert sum(map(sum, result["confusion_matrix"])) == 30
    assert result["baseline_accuracy"] == pytest.approx(1 / 3)
    assert len(result["errors"]) == round((1 - result["accuracy"]) * 30)


def test_duplicate_data_is_rejected():
    raw = b"text,label,split\nSame text,positive,train\nsame text!,negative,test\n"
    with pytest.raises(ValueError, match="Duplicate"):
        load_data(io.BytesIO(raw))


def test_batch_keeps_empty_rows_and_handles_literal_na(trained):
    _, model = trained
    frame = read_batch(b'text,student_id\n"",123\nNA,234\nThe teacher is helpful,345\n')
    result = analyze_batch(model, frame)
    assert len(result) == 3
    assert result.iloc[0].sentiment == "empty"
    assert frame.iloc[1].text == "NA"
    assert "student_id" not in result


@pytest.mark.parametrize("raw", [b"wrong\nhello", b"text\n", b"", b"\xff\xfe\xfa", b"text\n" + b"a" * 5001])
def test_invalid_batch_is_rejected(raw):
    with pytest.raises(ValueError):
        read_batch(raw)


def test_csv_export_neutralizes_formulas():
    frame = pd.DataFrame({"text": ["=SUM(1)", "  +1", "@value", "ordinary"]})
    parsed = pd.read_csv(io.BytesIO(export_csv(frame)))
    assert parsed.text.iloc[0].startswith("'=")
    assert parsed.text.iloc[1].startswith("'")
    assert parsed.text.iloc[2].startswith("'@")
    assert parsed.text.iloc[3] == "ordinary"
