"""Download the IMDB movie review dataset and convert it to text,label CSV."""
import argparse
import csv
import gzip
import urllib.request
from pathlib import Path

URL = ("https://raw.githubusercontent.com/rasbt/python-machine-learning-book-3rd-edition/"
       "master/ch08/movie_data.csv.gz")
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "movie_data.csv.gz"
OUT_PATH = ROOT / "data" / "imdb_reviews.csv"
LABELS = {"1": "positive", "0": "negative"}


def download_raw():
    if RAW_PATH.exists():
        return
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, RAW_PATH)


def convert():
    download_raw()
    rows = []
    with gzip.open(RAW_PATH, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            text = row["review"].strip().replace("<br />", " ")
            rows.append((text, LABELS[row["sentiment"]]))
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} reviews to {OUT_PATH}")
    return rows


def make_sample(rows, n):
    import random
    random.seed(42)
    per_class = n // 2
    pos = [r for r in rows if r[1] == "positive"]
    neg = [r for r in rows if r[1] == "negative"]
    sample = random.sample(pos, per_class) + random.sample(neg, per_class)
    random.shuffle(sample)
    out = ROOT / "data" / "imdb_sample.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(sample)
    print(f"Wrote {len(sample)} sample reviews to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0, help="Also write a balanced sample of this size")
    args = parser.parse_args()
    rows = convert()
    if args.sample:
        make_sample(rows, args.sample)
