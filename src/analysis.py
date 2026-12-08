"""Session-independent analysis entry points shared by Streamlit and the demo."""

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .audio import FORMATS, RecordingError, decode_recording
from .feedback import generate_feedback
from .nlp import WORDS, summarize_stats
from .stt import transcribe
from .voice import analyze_voice

SAMPLE_TEXT = (
    "A longer library day gives more people a chance to use a public resource. "
    "Consider a student whose last class ends at four. By the time she gets to the library, "
    "she has just twenty minutes to study. So I propose keeping one branch open late, "
    "two nights a week, for three months. We can count evening visits, ask students "
    "what they used, and compare the cost with our current hours. If the pilot works, "
    "we will have evidence to bring to the next budget meeting."
)
SAMPLE_SECONDS = 40


def analyze_transcript(text, duration=None):
    text = text.strip()
    if not WORDS.search(text):
        raise ValueError("Enter a transcript containing at least one word.")
    if duration is not None and (not isfinite(duration) or duration <= 0):
        raise ValueError("Enter a positive duration or leave it blank.")
    nlp = summarize_stats(text, duration)
    return {
        "transcript": text,
        "duration_seconds": duration,
        "nlp": nlp,
        "voice": None,
        "posture": None,
        "tips": generate_feedback(nlp),
        "warnings": [],
    }


def analyze_recording(content, suffix, progress=lambda message: None):
    suffix = suffix.lower()
    if suffix not in FORMATS:
        raise RecordingError("Choose an MP4, WAV, or MP3 recording.")
    with TemporaryDirectory(prefix="debate-coach-") as directory:
        source = Path(directory) / ("recording" + suffix)
        wav = Path(directory) / "audio.wav"
        progress("Preparing audio…")
        source.write_bytes(content)
        decode_recording(source, wav)
        progress("Transcribing speech…")
        text, duration = transcribe(wav)
        if not WORDS.search(text):
            raise RecordingError(
                "No speech was detected. Try a clip with a clearer speaking voice."
            )
        report = analyze_transcript(text, duration)
        progress("Measuring voice…")
        report["voice"] = analyze_voice(wav)
        if suffix == ".mp4":
            progress("Checking camera framing…")
            try:
                from .posture import analyze_posture
            except (ImportError, OSError):
                report["warnings"].append(
                    "Camera analysis is unavailable. Install requirements-posture.txt and its system dependencies to enable it."
                )
            else:
                try:
                    report["posture"] = analyze_posture(source)
                except (OSError, RuntimeError, ValueError):
                    report["warnings"].append("Camera frames could not be analyzed for this clip.")
        report["tips"] = generate_feedback(report["nlp"], report["voice"], report["posture"])
        return report
