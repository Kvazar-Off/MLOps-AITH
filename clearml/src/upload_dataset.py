from pathlib import Path
from clearml import Dataset

DATA_DIR = Path(__file__).parent.parent / "data"
CSV_PATH = DATA_DIR / "sentiment.csv"

def main():
    dataset = Dataset.create(
        dataset_name="Sentiment Dataset",
        dataset_project="Sentiment Classification",
        dataset_version="1.0",
        description="UCI Sentiment Labelled Sentences (amazon, imdb, yelp)",
    )
    dataset.add_files(path=str(CSV_PATH))
    dataset.upload()
    dataset.finalize()
    print(f"Dataset uploaded. ID: {dataset.id}")

if __name__ == "__main__":
    main()
