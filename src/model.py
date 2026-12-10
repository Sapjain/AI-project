"""Text classifier: build, train, evaluate, save, load, and predict."""
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def build_model():
    return make_pipeline(TfidfVectorizer(lowercase=True, ngram_range=(1, 2)), LogisticRegression(max_iter=1000))


def train(model, texts, labels):
    model.fit(texts, labels)
    return model


def predict(model, texts):
    return list(model.predict(texts))


def evaluate(model, texts, labels):
    preds = predict(model, texts)
    return accuracy_score(labels, preds), classification_report(labels, preds, zero_division=0)


def train_and_evaluate(texts, labels, test_size=0.2, seed=42):
    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=test_size, random_state=seed, stratify=labels)
    model = train(build_model(), X_train, y_train)
    accuracy, report = evaluate(model, X_test, y_test)
    return model, accuracy, report


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run the 'train' command first.")
    return joblib.load(path)


def predict_with_confidence(model, texts):
    probs = model.predict_proba(texts)
    classes = model.classes_
    results = []
    for row in probs:
        best = row.argmax()
        results.append((str(classes[best]), float(row[best])))
    return results
