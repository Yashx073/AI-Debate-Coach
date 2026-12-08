"""Clean the bundled debate transcripts, and the optional UN corpus when present."""

import argparse
import re
import zipfile
from pathlib import Path

import pandas as pd


def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", "", str(text))
    return " ".join(re.sub(r"[^a-zA-Z\s]", "", text).lower().split())


def clean_data(directory):
    debates = pd.read_csv(directory / "2020 Debate Transcripts.csv", encoding="latin1")
    debates.rename(
        columns={
            "Discourse w/names": "discourse_with_names",
            "Discourse w/o names": "discourse_without_names",
            "SpeakerInfo": "speaker_info",
            "Original Row information": "row_info",
        },
        inplace=True,
    )
    for field in ("discourse_with_names", "discourse_without_names"):
        debates[field] = debates[field].map(clean_text)
    debates.to_csv(directory / "debates_clean.csv", index=False)
    un_source = directory / "un-general-debates.csv"
    if un_source.is_file():
        frame = pd.read_csv(un_source, encoding="latin1")
        frame["text"] = frame["text"].map(clean_text)
        frame.to_csv(directory / "un_general_clean.csv", index=False)
        with zipfile.ZipFile(
            directory / "cleaned_datasets.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for name in ("debates_clean.csv", "un_general_clean.csv"):
                archive.write(directory / name, arcname=name)
    return len(debates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    print(f"Cleaned {clean_data(parser.parse_args().data_dir)} debate rows.")
