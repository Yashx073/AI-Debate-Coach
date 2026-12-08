"""Standardize the cleaned transcripts and create deterministic training and test sets."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data(directory):
    frame = pd.read_csv(directory / "debates_clean.csv").rename(
        columns={
            "discourse_without_names": "text",
            "Party": "party",
            "Topic": "topic",
            "Speaker": "speaker",
        }
    )
    frame = frame.loc[frame["text"].fillna("").str.strip().ne("")]
    train, test = train_test_split(frame, test_size=0.2, random_state=42, stratify=frame["party"])
    for name, subset in [("debates_standardized", frame), ("train", train), ("test", test)]:
        subset.to_csv(directory / f"{name}.csv", index=False)
    print(f"Prepared {len(train)} training rows and {len(test)} test rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    prepare_data(parser.parse_args().data_dir)
