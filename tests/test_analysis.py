import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src import analysis, nlp, youtube_search
from src.feedback import generate_feedback


def test_transcript_metrics_and_bundled_topic():
    report = analysis.analyze_transcript("Um, you know, healthcare funds healthcare.", 3)
    stats = report["nlp"]
    assert stats["word_count"] == 6 and stats["wpm"] == 120
    assert stats["fillers"] == {"um": 1, "you know": 1}
    assert stats["keywords"][0] == "healthcare"
    assert (
        "healthcare"
        in nlp.predict_topic(
            "Affordable healthcare is a right. We need universal health insurance and coverage for everyone."
        ).lower()
    )
    assert nlp.predict_topic(analysis.SAMPLE_TEXT) == "N/A"
    assert report["voice"] is report["posture"] is None
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_no_duration_empty_input_and_unseen_vocabulary():
    assert analysis.analyze_transcript("Hello")["nlp"]["wpm"] is None
    assert nlp.predict_topic("zzqqxx") == "N/A"
    assert nlp.detect_fillers("plum unlike someone you\nknow") == {"you know": 1}
    with pytest.raises(ValueError, match="at least one word"):
        analysis.analyze_transcript("… ")
    with pytest.raises(ValueError, match="duration"):
        analysis.analyze_transcript("Hello", -1)
    tips = generate_feedback({"wpm": None}, {"pitch": {}}, {"facing_camera_ratio": None})
    assert all("pitch" not in tip and "camera" not in tip for tip in tips)


def test_recommendations_only_use_configured_key(monkeypatch):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    with patch.object(youtube_search.requests, "get") as get:
        assert youtube_search.search_videos(["libraries"]) == []
        get.assert_not_called()
        monkeypatch.setenv("YOUTUBE_API_KEY", "unit-test")
        get.return_value.json.return_value = {
            "items": [
                {
                    "id": {"videoId": "aBcDeFgHiJ0"},
                    "snippet": {"title": "Facts &amp; examples", "channelTitle": "Coach"},
                }
            ]
        }
        assert youtube_search.search_videos(["libraries"])[0]["title"] == "Facts & examples"
        assert get.call_args.kwargs["params"]["q"] == "libraries"


def test_caption_matches_are_whole_words_and_unique():
    with patch.object(youtube_search, "YouTubeTranscriptApi") as client:
        client.return_value.fetch.return_value = [
            SimpleNamespace(start=0.0, text="delivery"),
            SimpleNamespace(start=3.1, text="live here"),
            SimpleNamespace(start=3.9, text="Live there"),
        ]
        assert youtube_search.best_timestamps("test", ["live"]) == [3]


def test_cleanup_after_failed_decode(monkeypatch):
    paths = []

    def fail(source, wav):
        paths.append(Path(source).parent)
        assert source.read_bytes() == b"broken"
        raise analysis.RecordingError("damaged")

    monkeypatch.setattr(analysis, "decode_recording", fail)
    with pytest.raises(analysis.RecordingError):
        analysis.analyze_recording(b"broken", ".mp4")
    assert not paths[0].exists()
