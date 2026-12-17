"""Compare model variants on training-only validation and save the best recall model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.csv"
MODEL_OUT = ROOT / "models" / "spam_classifier.joblib"
PRECISION_FLOOR = 0.95
SEED = 17


def candidates() -> dict[str, Pipeline]:
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, strip_accents="unicode", sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    return {
        "word_tfidf_logreg": Pipeline([("tfidf", word), ("classifier", LogisticRegression(C=1, max_iter=1000, random_state=42))]),
        "word_tfidf_balanced": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, strip_accents="unicode", sublinear_tf=True)), ("classifier", LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42))]),
        "char_tfidf_logreg": Pipeline([("tfidf", char), ("classifier", LogisticRegression(C=1, max_iter=1000, random_state=42))]),
        "word_char_tfidf": Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, strip_accents="unicode", sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
            ])),
            ("classifier", LogisticRegression(C=1, max_iter=1000, random_state=42)),
        ]),
    }


def best_cutoff(model: Pipeline, text: pd.Series, labels: pd.Series) -> tuple[float, float, float]:
    idx = list(model.classes_).index("spam")
    prob = model.predict_proba(text)[:, idx]
    truth = labels.eq("spam").astype(int)
    ranked = []
    for threshold in sorted(set([0.0, 1.0, *prob.tolist()])):
        pred = (prob >= threshold).astype(int)
        p = precision_score(truth, pred, zero_division=0)
        r = recall_score(truth, pred, zero_division=0)
        if p >= PRECISION_FLOOR:
            ranked.append((r, p, threshold))
    if not ranked:
        return 0.0, 0.0, 1.01
    recall, precision, threshold = max(ranked)
    return precision, recall, threshold


def main() -> None:
    if not TRAIN.exists():
        raise FileNotFoundError(f"Missing {TRAIN}; run src.prepare_data first.")
    df = pd.read_csv(TRAIN).dropna(subset=["text", "label"])
    fit, val = train_test_split(df, test_size=0.20, random_state=SEED, stratify=df["label"])
    results = []
    for name, model in candidates().items():
        model.fit(fit["text"].astype(str), fit["label"].astype(str))
        precision, recall, threshold = best_cutoff(model, val["text"].astype(str), val["label"])
        results.append((recall, precision, name, threshold))
        print(f"{name:24s} validation precision={precision:.4f} recall={recall:.4f} threshold={threshold:.6f}")

    recall, precision, name, threshold = max(results)
    if threshold > 1:
        raise RuntimeError("No candidate reached the validation spam precision floor.")
    final = candidates()[name]
    final.fit(df["text"].astype(str), df["label"].astype(str))
    bundle = {
        "model": final,
        "threshold": float(threshold),
        "positive_label": "spam",
        "selected_model": name,
        "min_validation_spam_precision": PRECISION_FLOOR,
        "validation_spam_precision": float(precision),
        "validation_spam_recall": float(recall),
        "validation_seed": SEED,
    }
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_OUT)
    print(f"\nSelected {name}: validation precision={precision:.4f}, recall={recall:.4f}")
    print(f"Refit on {len(df):,} training rows; saved {MODEL_OUT}")


if __name__ == "__main__":
    main()
