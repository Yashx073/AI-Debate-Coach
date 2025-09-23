# audio.py
import ffmpeg
import os
import uuid

def extract_wav_from_video(video_bytes: bytes, in_suffix: str = ".mp4", sr: int = 16000):
    """Return path to a .wav extracted from video bytes (mono, target sr)."""
    os.makedirs("temp", exist_ok=True)
    in_path = os.path.join("temp", f"{uuid.uuid4()}{in_suffix}")
    out_path = os.path.join("temp", f"{uuid.uuid4()}.wav")

    with open(in_path, "wb") as f:
        f.write(video_bytes)

    try:
        (
            ffmpeg
            .input(in_path)
            .output(
                out_path,
                format='wav',
                acodec='pcm_s16le',  # WAV codec
                ac=1,                # mono
                ar=sr,               # resample to 16kHz
                af='loudnorm'        # normalize loudness
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        print("FFMPEG ERROR - STDOUT:", e.stdout.decode(errors="ignore"))
        print("FFMPEG ERROR - STDERR:", e.stderr.decode(errors="ignore"))
        raise RuntimeError("FFmpeg failed, see logs above.") from e

    return out_path
