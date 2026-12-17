"""Tune a spam decision threshold on a validation split of training data only."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "train.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "spam_classifier.joblib"
RANDOM_STATE = 17
VALIDATION_SIZE = 0.20
MIN_SPAM_PRECISION = 0.95


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, strip_accents="unicode")),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def tune(train_path: Path, model_path: Path) -> dict:
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_path}. Run src.prepare_data first.")
    df = pd.read_csv(train_path, encoding="utf-8").dropna(subset=["text", "label"])
    if set(df["label"].unique()) != {"not_spam", "spam"}:
        raise ValueError("Training CSV must contain both not_spam and spam labels.")

    fit_df, val_df = train_test_split(
        df, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    validation_model = make_pipeline()
    validation_model.fit(fit_df["text"].astype(str), fit_df["label"].astype(str))
    spam_column = list(validation_model.classes_).index("spam")
    probabilities = validation_model.predict_proba(val_df["text"].astype(str))[:, spam_column]
    truth = val_df["label"].eq("spam").astype(int)

    # Try every observed score boundary; maximize recall subject to the
    # validation precision floor. Tie-break toward higher precision.
    candidates = sorted(set([0.0, 1.0, *probabilities.tolist()]))
    eligible = []
    for cutoff in candidates:
        pred = (probabilities >= cutoff).astype(int)
        precision = precision_score(truth, pred, zero_division=0)
        recall = recall_score(truth, pred, zero_division=0)
        if precision >= MIN_SPAM_PRECISION:
            eligible.append((recall, precision, cutoff))
    if not eligible:
        raise RuntimeError(f"No threshold reached {MIN_SPAM_PRECISION:.0%} validation spam precision.")
    val_recall, val_precision, threshold = max(eligible)

    # Only training rows are used here. The held-out test file is never loaded.
    final_model = make_pipeline()
    final_model.fit(df["text"].astype(str), df["label"].astype(str))
    bundle = {
        "model": final_model,
        "threshold": float(threshold),
        "positive_label": "spam",
        "min_validation_spam_precision": MIN_SPAM_PRECISION,
        "validation_spam_precision": float(val_precision),
        "validation_spam_recall": float(val_recall),
        "validation_size": len(val_df),
        "validation_seed": RANDOM_STATE,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    print(f"Training rows: {len(df):,}; validation rows: {len(val_df):,}")
    print(f"Selected spam threshold: {threshold:.6f}")
    print(f"Validation spam precision: {val_precision:.4f} (minimum {MIN_SPAM_PRECISION:.2f})")
    print(f"Validation spam recall: {val_recall:.4f}")
    print(f"Refit on all training rows; saved model bundle: {model_path}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN, help="Prepared training CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Output model bundle path")
    args = parser.parse_args()
    tune(args.train, args.model)


if __name__ == "__main__":
    main()
