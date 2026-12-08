"""English speech transcription with a local default and an opt-in cloud engine."""

import os
from functools import lru_cache
from pathlib import Path

from .audio import RecordingError, wav_duration


@lru_cache(maxsize=1)
def _whisper_model(name, device):
    from faster_whisper import WhisperModel

    return WhisperModel(name, device=device, compute_type="default" if device == "cuda" else "int8")


def transcribe_whisper(wav_path, model_name=None):
    name = model_name or os.getenv("WHISPER_MODEL", "base.en")
    device = os.getenv("WHISPER_DEVICE", "cpu").lower()
    if device not in {"cpu", "cuda"}:
        raise RecordingError("Set WHISPER_DEVICE to cpu or cuda.")
    try:
        model = _whisper_model(name, device)
        segments, _ = model.transcribe(str(wav_path), language="en", vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise RecordingError(
            "Local transcription failed. Check the model name, the first-run download "
            "connection, and the selected Whisper device."
        ) from exc
    return text, wav_duration(wav_path)


def transcribe_google(wav_path, language_code="en-US"):
    duration = wav_duration(wav_path)
    if duration > 60:
        raise RecordingError(
            "Google synchronous transcription accepts clips up to 60 seconds. Use Whisper for this recording."
        )
    try:
        from google.api_core.exceptions import GoogleAPIError
        from google.auth.exceptions import GoogleAuthError
        from google.cloud import speech
    except ImportError as exc:
        raise RecordingError(
            "Install requirements-google.txt to use Google transcription."
        ) from exc
    try:
        response = speech.SpeechClient().recognize(
            config=speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                language_code=language_code,
                enable_automatic_punctuation=True,
                audio_channel_count=1,
                sample_rate_hertz=16000,
            ),
            audio=speech.RecognitionAudio(content=Path(wav_path).read_bytes()),
            timeout=90,
        )
    except (GoogleAPIError, GoogleAuthError) as exc:
        raise RecordingError(
            "Google transcription failed. Check cloud credentials, Speech API access, and connectivity."
        ) from exc
    text = " ".join(r.alternatives[0].transcript for r in response.results if r.alternatives)
    return text.strip(), duration


def transcribe(wav_path):
    engine = os.getenv("TRANSCRIBE_ENGINE", "whisper").lower()
    if engine == "google":
        return transcribe_google(wav_path)
    if engine == "whisper":
        return transcribe_whisper(wav_path)
    raise RecordingError("Set TRANSCRIBE_ENGINE to whisper or google.")
