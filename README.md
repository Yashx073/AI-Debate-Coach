# AI Debate Coach

Practice a speech, measure its delivery, and download a coaching report. The Streamlit app accepts an English transcript, an MP3 or WAV recording, or an MP4 video. Select **Try a sample transcript** for a complete report without a model download or API key.

## Run locally

Use Python 3.11 or 3.12. Recordings and the audio demo also require the FFmpeg executable on your PATH. On macOS, run `brew install ffmpeg`. On Ubuntu or Debian, run `sudo apt-get install ffmpeg`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`. Open the local URL printed by Streamlit.

## Try a rehearsal

- **Transcript** — Paste your speech and optionally enter its duration in seconds. The report includes word count, pace, possible fillers, recurring keywords, text sentiment, and the closest label from the bundled debate-topic classifier.
- **Recording** — Upload up to 100 MB and 20 minutes. The app transcribes speech, measures pitch in voiced frames, and estimates the proportion of quiet frames. Words per minute uses the full clip duration, including pauses. Whisper downloads the English base model on first use and reuses it locally.
- **Camera framing** — Install `requirements-posture.txt` to also analyze MP4s with MediaPipe. The report gives the percentage of sampled frames with a detected face and the mean absolute head tilt across detections. Audio and transcript analysis work independently of this feature.
- **Report** — Review the suggested rehearsal exercises, inspect the transcript, and select **Download JSON report**. Editing the input clears the previous report.

To try a recording, run `python download_demo.py` and upload the resulting `sample-speech.wav`. The script retrieves the short JFK clip from the [Whisper test fixtures](https://github.com/openai/whisper/blob/v20250625/tests/jfk.flac). For a terminal-only transcript demo, run `python demo.py`.

## Optional configuration

Copy `.env.sample` to `.env` in the project root to override the defaults. Local speech analysis needs no credentials.

| Setting | Behavior |
| --- | --- |
| `TRANSCRIBE_ENGINE` | Defaults to `whisper`, powered by faster-whisper. Set to `google` to send recordings to Google Cloud Speech-to-Text. |
| `WHISPER_MODEL` | Defaults to `base.en`. Accepts a faster-whisper model name or a local CTranslate2 Whisper model directory. |
| `WHISPER_DEVICE` | Defaults to `cpu` with int8 inference. Use `cuda` with a compatible NVIDIA runtime. |
| `YOUTUBE_API_KEY` | Enables **Search videos** under **Related videos**. Clicking it sends the displayed terms to YouTube and looks for matching timestamps in available English captions. |

For Google speech recognition, install `python -m pip install -r requirements-google.txt`, enable the Cloud Speech-to-Text API, and configure Application Default Credentials. This app uses synchronous recognition and accepts up to 60 seconds per Google request.

For camera analysis, run `python -m pip install -r requirements-posture.txt`. Linux hosts may also need OpenCV runtime libraries such as `libgl1` and `libglib2.0-0`. Install both optional requirements in the same pip invocation if you want both features.

The app creates an isolated temporary directory per recording and removes its media files after analysis or an error. Streamlit holds the upload and report in session memory. Model weights are cached separately. Keep API keys and cloud credential files outside version control.

## Models and training

The bundled topic model uses TF–IDF and logistic regression on labeled turns from the 2020 debate dataset in `data/`. It reports a topic only when the highest class score reaches 0.15. Even then, general speeches may match a debate-specific label poorly. Sentiment comes from TextBlob polarity. Filler counts include context-dependent expressions such as “like” and “so”, which are worth checking in the transcript.

Run these commands from the repository root to rebuild the data and models.

```bash
python data/clean.py
python -m training.prepare_data
python -m training.train_topic_model
python -m training.train_sentiment_model
```

The training commands evaluate on `data/test.csv` and write artifacts to `data/models/`. The sentiment training command fits a classifier to TextBlob-generated labels for experimentation. Each command accepts `--data-dir` for a separate dataset or output workspace.

## Local checks

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

The test suite uses local audio fixtures and requires FFmpeg. GitHub Actions runs the same checks on Python 3.11 and 3.12.

The project code is distributed under the [MIT License](LICENSE).
