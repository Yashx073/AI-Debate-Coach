"""Print a complete sample report without downloading a speech model."""

import json

from src.analysis import SAMPLE_SECONDS, SAMPLE_TEXT, analyze_transcript

if __name__ == "__main__":
    print(json.dumps(analyze_transcript(SAMPLE_TEXT, SAMPLE_SECONDS), indent=2))
