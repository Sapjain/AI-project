import pytest
from src.data import load_dataset


def test_loads_sample_dataset():
    texts, labels = load_dataset("data/imdb_sample.csv")
    assert len(texts) == len(labels) == 2000
    assert set(labels) == {"positive", "negative"}


def test_skips_empty_rows(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("text,label\ngood,positive\n,negative\nbad,\n", encoding="utf-8")
    texts, labels = load_dataset(path)
    assert texts == ["good"]
    assert labels == ["positive"]


def test_missing_columns_raises(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("sentence,sentiment\ngood,positive\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(path)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_dataset("data/does_not_exist.csv")


def test_empty_dataset_raises(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("text,label\n,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(path)
