import io
import wave

import numpy as np
import pytest

from src import analysis, stt
from src.audio import RecordingError, decode_recording
from src.voice import analyze_voice


def wav_bytes(seconds, frequency=0):
    time = np.arange(16000 * seconds) / 16000
    signal = (np.sin(2 * np.pi * frequency * time) * 16000).astype("<i2")
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(signal.tobytes())
    return data.getvalue()


def test_audio_pipeline_with_real_decoder_and_pitch(monkeypatch):
    monkeypatch.setattr(
        analysis, "transcribe", lambda path: ("One two three four.", stt.wav_duration(path))
    )
    report = analysis.analyze_recording(wav_bytes(2, 220), ".WAV")
    assert report["nlp"]["wpm"] == 120
    assert report["voice"]["pitch"]["mean"] == pytest.approx(220, abs=2)
    assert report["posture"] is None


def test_silence_and_bad_media(tmp_path, monkeypatch):
    path = tmp_path / "input.wav"
    path.write_bytes(wav_bytes(1))
    stats = analyze_voice(path)
    assert stats["pitch"] == {}
    assert stats["pause_ratio"] == 1
    monkeypatch.setattr(analysis, "transcribe", lambda path: ("", 1))
    with pytest.raises(RecordingError, match="No speech"):
        analysis.analyze_recording(path.read_bytes(), ".wav")
    path.write_bytes(b"bad recording")
    with pytest.raises(RecordingError, match="decode"):
        decode_recording(path, tmp_path / "audio.wav")


def test_google_duration_limit_and_engine_selection(tmp_path, monkeypatch):
    path = tmp_path / "long.wav"
    path.write_bytes(wav_bytes(61))
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "google")
    with pytest.raises(RecordingError, match="60 seconds"):
        stt.transcribe(path)
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "typo")
    with pytest.raises(RecordingError, match="TRANSCRIBE_ENGINE"):
        stt.transcribe(path)
