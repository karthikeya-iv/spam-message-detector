"""Evaluate a saved spam model once on the held-out test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST = PROJECT_ROOT / "data" / "test.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "spam_classifier.joblib"
LABELS = ["not_spam", "spam"]


def evaluate(test_path: Path, model_path: Path) -> None:
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: {test_path}. Run src.prepare_data first.")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run src.train_model first.")
    test = pd.read_csv(test_path, encoding="utf-8").dropna(subset=["text", "label"])
    saved = joblib.load(model_path)
    # Support the original pipeline and the tuned model+threshold bundle.
    model = saved["model"] if isinstance(saved, dict) else saved
    threshold = saved.get("threshold") if isinstance(saved, dict) else None
    messages = test["text"].astype(str)
    if threshold is None:
        predicted = model.predict(messages)
    else:
        spam_column = list(model.classes_).index("spam")
        probabilities = model.predict_proba(messages)[:, spam_column]
        predicted = pd.Series(
            ["spam" if score >= threshold else "not_spam" for score in probabilities],
            index=test.index,
        )
        print(f"Locked spam decision threshold: {threshold:.6f}\n")
    print(f"Evaluated {len(test):,} held-out messages\n")
    print(classification_report(test["label"], predicted, labels=LABELS, zero_division=0, digits=4))
    matrix = confusion_matrix(test["label"], predicted, labels=LABELS)
    print("Confusion matrix (rows=actual, columns=predicted; order: not_spam, spam):")
    print(matrix)
    print("\nFor spam, prioritize recall while checking false alarms on not_spam.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST, help="Held-out test CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Saved model pipeline")
    args = parser.parse_args()
    evaluate(args.test, args.model)


if __name__ == "__main__":
    main()
