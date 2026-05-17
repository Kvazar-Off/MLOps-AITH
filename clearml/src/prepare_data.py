import os
import zipfile
import urllib.request
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip"
ZIP_PATH = DATA_DIR / "sentiment.zip"
EXTRACT_DIR = DATA_DIR / "sentiment"

def download():
    if not ZIP_PATH.exists():
        print("Downloading dataset...")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    else:
        print("Dataset already downloaded.")

    if not EXTRACT_DIR.exists():
        print("Extracting...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as z:
            z.extractall(EXTRACT_DIR)
    else:
        print("Already extracted.")

def load_and_save():
    files = [
        ("amazon_cells_labelled.txt", "amazon"),
        ("imdb_labelled.txt", "imdb"),
        ("yelp_labelled.txt", "yelp"),
    ]
    rows = []
    for fname, source in files:
        fpath = EXTRACT_DIR / "sentiment labelled sentences" / fname
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) == 2:
                    text, label = parts
                    rows.append({"text": text, "label": int(label), "source": source})
    df = pd.DataFrame(rows)
    output_path = DATA_DIR / "sentiment.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    return output_path

if __name__ == "__main__":
    download()
    load_and_save()
