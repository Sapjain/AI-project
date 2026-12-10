# Movie Review Sentiment Analyzer

A scikit-learn text classifier that labels movie reviews as positive or negative. It includes a command-line tool and a small web page.

## Setup

```bash
python -m venv venv
# Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

## Get the data

The dataset files are generated locally and are not committed to this repository. Run this command to download the IMDB Large Movie Review Dataset and create the 2,000-review sample used by the quick-start workflow and tests:

```bash
python scripts/prepare_imdb.py --sample 2000
```

## Train and evaluate

```bash
python main.py train --data data/imdb_sample.csv
```

For training on the complete dataset, use `python main.py train --data data/imdb_reviews.csv`.

## Predict

```bash
python main.py predict "A brilliant, moving film with superb acting" "Dull and far too long"
```

## Web app

```bash
python app.py
```

Open http://127.0.0.1:8000. On first start, the app trains a model using `data/imdb_reviews.csv` if available, otherwise `data/imdb_sample.csv`; generate the sample first if neither dataset exists.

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
- `Dockerfile` — container build and run setup

## Limitations

The model uses bag-of-words features, is trained on English movie reviews, and may miss sarcasm or context-dependent meaning. The web app has no built-in authentication or rate limiting; add these before public production use.
