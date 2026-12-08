"""Decode supported recordings into the WAV format shared by both transcribers."""

import os
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp

FORMATS = {".wav": "wav", ".mp3": "mp3", ".mp4": "mov"}
MAX_SECONDS = 20 * 60


class RecordingError(ValueError):
    """A recording could not be processed. The message can be shown to the speaker."""


def wav_duration(path):
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def decode_recording(source: Path, destination: Path, sample_rate: int = 16000):
    """Decode only the first audio stream, bounding output even for compressed inputs."""
    demuxer = FORMATS.get(source.suffix.lower())
    if demuxer is None:
        raise RecordingError("Choose an MP4 video, WAV file, or MP3 file.")
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-f",
        demuxer,
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-t",
        str(MAX_SECONDS + 1),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=180)
    except FileNotFoundError as exc:
        raise RecordingError("Install FFmpeg and make sure ffmpeg is on your PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RecordingError("Decoding timed out. Try a shorter clip.") from exc
    except subprocess.CalledProcessError as exc:
        raise RecordingError(
            "Could not decode the recording. Check that it plays and has an audio track."
        ) from exc
    duration = wav_duration(destination)
    if duration <= 0:
        raise RecordingError("The recording contains no audio samples.")
    if duration > MAX_SECONDS:
        raise RecordingError("Choose a recording of 20 minutes or less.")


def extract_wav_from_video(video_bytes: bytes, in_suffix: str = ".mp4", sr: int = 16000):
    """Return a temporary WAV path. The caller owns the output file."""
    if in_suffix.lower() not in FORMATS:
        raise RecordingError("Unsupported recording format.")
    with TemporaryDirectory() as work:
        source = Path(work) / ("recording" + in_suffix.lower())
        source.write_bytes(video_bytes)
        descriptor, name = mkstemp(suffix=".wav")
        os.close(descriptor)
        try:
            decode_recording(source, Path(name), sr)
            return name
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
