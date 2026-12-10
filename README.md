# Movie Review Sentiment Analyzer

A scikit-learn text classifier that labels movie reviews as positive or negative. It includes a command-line tool and a small web page.

## Setup

```bash
python -m venv venv
# Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

## Get the data

Run `python scripts/prepare_imdb.py` to download and prepare the IMDB Large Movie Review Dataset. The generated full dataset is kept out of Git.

## Train and evaluate

```bash
python main.py train --data data/imdb_reviews.csv
```

## Predict

```bash
python main.py predict "A brilliant, moving film with superb acting" "Dull and far too long"
```

## Web app

```bash
python app.py
```

Open http://127.0.0.1:8000.

## Tests

```bash
pytest
```

## Project structure

- `main.py` — command-line interface
- `app.py` — web interface
- `src/` — data loading and model implementation
- `scripts/` — dataset preparation
- `tests/` — unit tests

## Limitations

The model uses bag-of-words features, is trained on English movie reviews, and may miss sarcasm or context-dependent meaning. The web app has no built-in authentication or rate limiting; add these before public production use.
