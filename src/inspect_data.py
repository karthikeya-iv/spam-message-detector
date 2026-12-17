"""Inspect the UCI SMS Spam Collection file without changing the source data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = PROJECT_ROOT / "data" / "SMSSpamCollection"


def load_messages(path: Path) -> pd.DataFrame:
    """Load the original tab-separated UCI file (label, then message)."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        quoting=3,
        encoding="utf-8",
        on_bad_lines="error",
    )
    if list(df.columns) != ["label", "text"]:
        raise ValueError("Expected two fields per row: label and message text.")
    df["label"] = df["label"].astype("string").str.strip().str.lower()
    df["text"] = df["text"].astype("string")
    return df


def inspect(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download the UCI SMS Spam Collection, extract it, and place the "
            "file named SMSSpamCollection in the project's data folder. See data/README.md."
        )

    df = load_messages(path)
    allowed = {"ham", "spam"}
    unknown = sorted(set(df["label"].dropna().unique()) - allowed)
    print(f"File: {path}")
    print(f"Rows: {len(df):,}")
    print(f"Missing labels: {df['label'].isna().sum():,}")
    print(f"Missing/blank messages: {(df['text'].isna() | df['text'].str.strip().eq('')).sum():,}")
    print(f"Exact duplicate messages: {df['text'].duplicated().sum():,}")
    print("\nLabel counts:")
    counts = df["label"].value_counts(dropna=False)
    print(counts.to_string())
    print("\nLabel percentages:")
    print((counts / len(df) * 100).round(2).astype(str).add("%").to_string())
    lengths = df["text"].str.len()
    print("\nMessage length (characters):")
    print(lengths.describe(percentiles=[0.25, 0.5, 0.75]).round(1).to_string())
    if unknown:
        print(f"\nWARNING: unexpected labels found: {unknown}")
    if df["label"].isna().any() or df["text"].isna().any():
        print("WARNING: missing values need to be handled before training.")
    if df["text"].duplicated().any():
        print("NOTE: exact duplicate messages exist; review them before splitting the data.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH,
                        help="Path to the tab-separated SMSSpamCollection file")
    args = parser.parse_args()
    inspect(args.path)


if __name__ == "__main__":
    main()
