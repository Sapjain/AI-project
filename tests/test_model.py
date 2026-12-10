import pytest
from src.data import load_dataset
from src.model import build_model, load_model, predict, predict_with_confidence, save_model, train, train_and_evaluate


def test_model_learns_simple_sentiment():
    texts = ["great and wonderful", "awful and terrible"] * 5
    labels = ["positive", "negative"] * 5
    model = train(build_model(), texts, labels)
    assert predict(model, ["wonderful great"]) == ["positive"]
    assert predict(model, ["terrible awful"]) == ["negative"]


def test_train_and_evaluate_returns_valid_accuracy():
    texts, labels = load_dataset("data/imdb_sample.csv")
    _, accuracy, report = train_and_evaluate(texts, labels)
    assert 0.5 < accuracy <= 1.0
    assert "positive" in report and "negative" in report


def test_save_and_load_roundtrip(tmp_path):
    texts, labels = load_dataset("data/imdb_sample.csv")
    model = train(build_model(), texts, labels)
    path = tmp_path / "m.joblib"
    save_model(model, path)
    loaded = load_model(path)
    sample = ["I loved this film", "This movie was a waste of time"]
    assert predict(loaded, sample) == predict(model, sample)


def test_confidence_is_between_0_and_1():
    model = train(build_model(), ["good", "bad"], ["positive", "negative"])
    for label, conf in predict_with_confidence(model, ["good", "bad"]):
        assert label in {"positive", "negative"}
        assert 0.0 <= conf <= 1.0


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.joblib")
