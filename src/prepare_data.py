"""Validate the source corpus, remove duplicates, and create fixed train/test CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "SMSSpamCollection"
DEFAULT_OUTPUT = PROJECT_ROOT / "data"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_source(path: Path) -> pd.DataFrame:
    """Read the UCI source format: label, tab, message; no header row."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download and extract the UCI SMS Spam Collection into data/ first. "
            "See data/README.md."
        )
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        quoting=3,
        encoding="utf-8",
        on_bad_lines="error",
    )
    if df.shape[1] != 2:
        raise ValueError(f"Expected two columns (label and text); found {df.shape[1]}.")
    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize labels, reject invalid rows, and remove duplicate message text."""
    original_rows = len(df)
    df = df.copy()
    df["label"] = df["label"].astype("string").str.strip().str.lower()
    df["text"] = df["text"].astype("string").str.strip()

    missing = df["label"].isna() | df["text"].isna() | df["text"].eq("")
    removed_missing = int(missing.sum())
    df = df.loc[~missing].copy()

    # UCI labels ordinary messages as "ham"; use the explicit project label.
    df["label"] = df["label"].replace({"ham": "not_spam"})
    unexpected = sorted(set(df["label"].unique()) - {"spam", "not_spam"})
    if unexpected:
        raise ValueError(f"Unexpected labels: {unexpected}. Expected ham/spam.")

    # Never silently choose a class when identical text has conflicting labels.
    conflicts = df.groupby("text")["label"].nunique()
    conflicting_texts = conflicts[conflicts > 1].index
    if len(conflicting_texts):
        examples = list(conflicting_texts[:3])
        raise ValueError(
            f"Found {len(conflicting_texts)} message(s) with conflicting labels. "
            f"Review these before splitting. Examples: {examples}"
        )

    before_dedup = len(df)
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    removed_duplicates = before_dedup - len(df)
    if df["label"].nunique() != 2:
        raise ValueError("Both spam and ham examples are required for a stratified split.")
    counts = df["label"].value_counts()
    if counts.min() < 2:
        raise ValueError("Each class needs at least two rows for a train/test split.")

    return df, {
        "input_rows": original_rows,
        "removed_missing_or_blank": removed_missing,
        "removed_duplicate_messages": removed_duplicates,
        "clean_rows": len(df),
    }


def prepare(input_path: Path, output_dir: Path, test_size: float = TEST_SIZE) -> None:
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.10 and 0.50.")

    clean, report = clean_data(load_source(input_path))
    train, test = train_test_split(
        clean,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=clean["label"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path, test_path = output_dir / "train.csv", output_dir / "test.csv"
    train.to_csv(train_path, index=False, encoding="utf-8")
    test.to_csv(test_path, index=False, encoding="utf-8")

    print("Data preparation complete")
    print(f"Input rows: {report['input_rows']:,}")
    print(f"Removed missing/blank rows: {report['removed_missing_or_blank']:,}")
    print(f"Removed duplicate messages: {report['removed_duplicate_messages']:,}")
    print(f"Clean rows: {report['clean_rows']:,}")
    print(f"Train rows: {len(train):,}; test rows: {len(test):,}")
    print("Train label counts:")
    print(train["label"].value_counts().to_string())
    print("Test label counts:")
    print(test["label"].value_counts().to_string())
    print(f"Saved: {train_path}")
    print(f"Saved: {test_path}")
    print(f"Split settings: test_size={test_size}, random_state={RANDOM_STATE}, stratified")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Path to the raw tab-separated UCI file")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Folder where train.csv and test.csv are written")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE,
                        help="Fraction held out for testing (default: 0.20)")
    args = parser.parse_args()
    prepare(args.input, args.output_dir, args.test_size)


if __name__ == "__main__":
    main()
