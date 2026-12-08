"""Acoustic measurements on the normalized-format mono recording."""

import numpy as np
import parselmouth


def analyze_voice(wav_path):
    sound = parselmouth.Sound(str(wav_path))
    samples = sound.values[0]
    # Each 20 ms frame contributes one RMS observation to the quiet-time estimate.
    width = max(1, round(sound.sampling_frequency * 0.02))
    frame_starts = np.arange(0, samples.size, width)
    lengths = np.minimum(width, samples.size - frame_starts)
    rms = np.sqrt(np.add.reduceat(samples**2, frame_starts) / lengths)
    threshold = max(0.001, float(np.percentile(rms, 95)) * 0.1)

    pitch = {}
    if sound.duration >= 0.06:
        frequencies = sound.to_pitch(
            time_step=0.01, pitch_floor=65, pitch_ceiling=500
        ).selected_array["frequency"]
        voiced = frequencies[frequencies > 0]
        if voiced.size:
            pitch = {
                key: round(float(fn(voiced)), 2)
                for key, fn in (
                    ("mean", np.mean),
                    ("min", np.min),
                    ("max", np.max),
                    ("std", np.std),
                )
            }
    return {
        "energy_mean": float(rms.mean()),
        "pitch": pitch,
        "pause_ratio": float(np.mean(rms < threshold)),
    }
