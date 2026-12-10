"""Load and validate labeled text datasets from CSV files."""
import csv
from pathlib import Path

REQUIRED_COLUMNS = {"text", "label"}


def load_dataset(path):
    """Read a CSV with text and label columns, skipping empty rows."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    texts, labels = [], []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"CSV must have the columns: {sorted(REQUIRED_COLUMNS)}")
        for row in reader:
            text = (row["text"] or "").strip()
            label = (row["label"] or "").strip()
            if text and label:
                texts.append(text)
                labels.append(label)
    if not texts:
        raise ValueError(f"No usable rows found in {path}")
    return texts, labels
