"""Command-line interface for the review sentiment analyzer.

Examples:
    python main.py train --data data/imdb_reviews.csv
    python main.py predict "A brilliant film" "Dull and far too long"
    python main.py predict --file reviews.txt
"""
import argparse
import csv
import sys

from src.data import load_dataset
from src.model import build_model, load_model, predict_with_confidence, save_model, train, train_and_evaluate

DEFAULT_MODEL = "models/sentiment.joblib"


def cmd_train(args):
    texts, labels = load_dataset(args.data)
    print(f"Loaded {len(texts):,} examples from {args.data}")
    _, accuracy, report = train_and_evaluate(texts, labels, test_size=args.test_size)
    print(f"\nHeld-out accuracy: {accuracy:.2%}\n")
    print(report)
    final_model = train(build_model(), texts, labels)
    save_model(final_model, args.model)
    print(f"Model saved to {args.model}")


def read_texts(args):
    texts = list(args.texts)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            texts += [line.strip() for line in f if line.strip()]
    return texts


def cmd_predict(args):
    texts = read_texts(args)
    if not texts:
        sys.exit("Give at least one review, or use --file.")
    model = load_model(args.model)
    results = predict_with_confidence(model, texts)
    for text, (label, confidence) in zip(texts, results):
        print(f"{label:>8}  {confidence:>4.0%}  |  {text[:80]}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "label", "confidence"])
            for text, (label, confidence) in zip(texts, results):
                writer.writerow([text, label, f"{confidence:.4f}"])
        print(f"\nSaved {len(texts)} results to {args.csv}")


def build_parser():
    parser = argparse.ArgumentParser(description="Movie review sentiment analyzer")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="Train and evaluate on a CSV dataset")
    p_train.add_argument("--data", default="data/imdb_sample.csv", help="CSV with text and label columns")
    p_train.add_argument("--model", default=DEFAULT_MODEL, help="Where to save the model")
    p_train.add_argument("--test-size", type=float, default=0.2, help="Fraction held out for evaluation")
    p_train.set_defaults(func=cmd_train)
    p_pred = sub.add_parser("predict", help="Predict sentiment for reviews")
    p_pred.add_argument("texts", nargs="*", help="Reviews to classify")
    p_pred.add_argument("--file", help="Text file with one review per line")
    p_pred.add_argument("--csv", help="Save results to a CSV file")
    p_pred.add_argument("--model", default=DEFAULT_MODEL, help="Path to a saved model")
    p_pred.set_defaults(func=cmd_predict)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
