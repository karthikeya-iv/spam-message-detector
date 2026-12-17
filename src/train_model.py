"""Train the baseline TF-IDF + Logistic Regression spam classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "train.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "spam_classifier.joblib"


def train(train_path: Path, model_path: Path) -> Pipeline:
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found: {train_path}\n"
            "Run `python -m src.prepare_data` first."
        )
    df = pd.read_csv(train_path, encoding="utf-8")
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("Training CSV must contain 'text' and 'label' columns.")
    df = df.dropna(subset=["text", "label"])
    if df["label"].nunique() != 2:
        raise ValueError("Training data must contain both spam and not_spam labels.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, strip_accents="unicode")),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(df["text"].astype(str), df["label"].astype(str))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Trained on {len(df):,} messages.")
    print("Training label counts:")
    print(df["label"].value_counts().to_string())
    print(f"Saved model pipeline: {model_path}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN,
                        help="Prepared training CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Output path for the trained model")
    args = parser.parse_args()
    train(args.train, args.model)


if __name__ == "__main__":
    main()
