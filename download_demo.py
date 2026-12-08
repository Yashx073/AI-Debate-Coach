"""Fetch the short JFK speech fixture from OpenAI Whisper and convert it to WAV."""

import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

SOURCE = "https://raw.githubusercontent.com/openai/whisper/v20250625/tests/jfk.flac"
SHA256 = "63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715"


def download_demo_file(destination=Path("sample-speech.wav")):
    destination = Path(destination)
    with TemporaryDirectory(dir=destination.parent) as directory:
        source = Path(directory) / "speech.flac"
        with requests.get(SOURCE, timeout=30) as response:
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != SHA256:
                raise ValueError("The downloaded fixture differs from the expected speech sample.")
            source.write_bytes(response.content)
        wav = Path(directory) / "speech.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wav),
            ],
            check=True,
        )
        wav.replace(destination)
    return destination


if __name__ == "__main__":
    try:
        print(f"Saved {download_demo_file()}")
    except (requests.RequestException, OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise SystemExit(f"Could not prepare the demo recording: {exc}") from exc
