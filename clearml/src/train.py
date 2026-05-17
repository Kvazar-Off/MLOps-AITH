import argparse
import joblib
from pathlib import Path

import pandas as pd
from clearml import Dataset, Logger, OutputModel, Task
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", type=str, required=True, help="ClearML Dataset ID")
    parser.add_argument("--max_features", type=int, default=1000)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--ngram_min", type=int, default=1)
    parser.add_argument("--ngram_max", type=int, default=1)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--task_name", type=str, default="Train Sentiment Model")
    args = parser.parse_args()

    Task.add_requirements("numpy", "1.26.4")
    Task.add_requirements("scikit-learn", "1.2.2")
    Task.add_requirements("pandas")
    Task.add_requirements("joblib")

    task = Task.init(
        project_name="Sentiment Classification",
        task_name=args.task_name,
        output_uri=True,
    )
    task.connect(vars(args))
    logger: Logger = task.get_logger()
    output_model = OutputModel(task=task, framework="scikit-learn")

    # Load dataset
    dataset = Dataset.get(dataset_id=args.dataset_id)
    local_path = dataset.get_local_copy()
    csv_path = Path(local_path) / "sentiment.csv"
    df = pd.read_csv(csv_path)

    train_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.random_state, stratify=df["label"]
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=args.max_features,
            ngram_range=(args.ngram_min, args.ngram_max),
        )),
        ("clf", LogisticRegression(C=args.C, max_iter=1000, random_state=args.random_state)),
    ])

    pipe.fit(train_df["text"], train_df["label"])

    pred = pipe.predict(test_df["text"])
    acc = accuracy_score(test_df["label"], pred)
    f1 = f1_score(test_df["label"], pred)
    cm = confusion_matrix(test_df["label"], pred)

    logger.report_single_value("accuracy", acc)
    logger.report_single_value("f1", f1)
    logger.report_confusion_matrix("confusion_matrix", "test", cm, xaxis="Predicted", yaxis="True")

    model_path = "model.pkl"
    joblib.dump(pipe, model_path, compress=True)
    output_model.update_weights(weights_filename=model_path)

    print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}")

if __name__ == "__main__":
    main()
