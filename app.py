"""Streamlit entry point for the AI Debate Coach."""

import json
import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

from src.analysis import SAMPLE_SECONDS, SAMPLE_TEXT, analyze_recording, analyze_transcript
from src.audio import RecordingError
from src.youtube_search import best_timestamps, search_videos


def clear_report():
    st.session_state.pop("report", None)
    st.session_state.pop("videos", None)


def load_sample():
    clear_report()
    st.session_state.mode = "Transcript"
    st.session_state.draft = SAMPLE_TEXT
    st.session_state.seconds = SAMPLE_SECONDS
    st.session_state.report = analyze_transcript(SAMPLE_TEXT, SAMPLE_SECONDS)


def show_recommendations(keywords):
    with st.expander("Related videos"):
        if not os.getenv("YOUTUBE_API_KEY"):
            st.caption("Set YOUTUBE_API_KEY in .env to enable video search.")
            return
        query = ", ".join(keywords) or "public speaking tips"
        st.caption(f"Search terms sent to YouTube when you select Search videos — {query}.")
        if st.button("Search videos"):
            try:
                with st.spinner("Finding videos and matching captions…"):
                    items = search_videos(keywords, max_results=3)
                    for item in items:
                        item["timestamps"] = best_timestamps(item["video_id"], keywords, top_k=2)
                    st.session_state.videos = items
            except (requests.RequestException, ValueError, KeyError):
                st.warning(
                    "YouTube search is unavailable. Check your API key, quota, and connection."
                )
        if st.session_state.get("videos") == []:
            st.caption("No matching videos found.")
        for item in st.session_state.get("videos", []):
            st.link_button(item["title"], item["url"])
            st.caption(item["channel"])
            for stamp in item["timestamps"]:
                st.link_button(
                    f"Watch from {stamp // 60}:{stamp % 60:02}", f"{item['url']}&t={stamp}s"
                )


def show_report(report):
    stats = report["nlp"]
    st.divider()
    st.header("Coaching report")
    words, pace, fillers = st.columns(3)
    words.metric("Words", stats["word_count"])
    pace.metric("Words per minute", "—" if stats["wpm"] is None else f"{stats['wpm']:.0f}")
    fillers.metric("Possible fillers", sum(stats["fillers"].values()))
    if report["duration_seconds"] is None:
        st.caption("Add a speaking duration to measure pace.")

    st.subheader("Next rehearsal")
    for tip in report["tips"]:
        st.markdown(f"- {tip}")
    for warning in report["warnings"]:
        st.info(warning)

    with st.expander("Transcript and language", expanded=True):
        st.text(report["transcript"])
        st.caption("Text sentiment")
        st.text(stats["sentiment"].capitalize())
        if stats["topic"] != "N/A":
            st.caption("Closest topic in the 2020 debate training set")
            st.text(stats["topic"])
        if stats["role"] != "N/A":
            st.text(f"Predicted role: {stats['role']}")
        if stats["keywords"]:
            st.text("Keywords · " + ", ".join(stats["keywords"]))
        if stats["fillers"]:
            st.table(
                [
                    {"Possible filler": term, "Count": count}
                    for term, count in sorted(stats["fillers"].items(), key=lambda item: -item[1])
                ]
            )
    if report["voice"]:
        with st.expander("Voice measurements"):
            voice = report["voice"]
            st.metric("Quiet audio frames", f"{voice['pause_ratio']:.0%}")
            if voice["pitch"]:
                pitch = voice["pitch"]
                st.metric("Mean voiced pitch", f"{pitch['mean']:.0f} Hz")
                st.text(
                    f"Range {pitch['min']:.0f}–{pitch['max']:.0f} Hz · Standard deviation {pitch['std']:.0f} Hz"
                )
            else:
                st.caption("No measurable voiced pitch in this clip.")
    if report["posture"]:
        with st.expander("Camera framing"):
            posture = report["posture"]
            st.text(f"Sampled frames · {posture['frames_sampled']}")
            if posture["facing_camera_ratio"] is not None:
                st.metric("Frames with a visible face", f"{posture['facing_camera_ratio']:.0%}")
            if posture["avg_head_tilt_deg"] is not None:
                st.metric("Mean absolute head tilt", f"{posture['avg_head_tilt_deg']:.1f}°")
    show_recommendations(stats["keywords"])
    st.download_button(
        "Download JSON report",
        json.dumps(report, indent=2, allow_nan=False),
        "debate_report.json",
        "application/json",
        on_click="ignore",
    )


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    st.set_page_config(page_title="AI Debate Coach", page_icon="🎙️", layout="centered")
    st.title("AI Debate Coach")
    st.write(
        "Bring a debate recording or transcript to measure your delivery and plan your next rehearsal."
    )
    mode = st.radio(
        "Practice input",
        ["Recording", "Transcript"],
        horizontal=True,
        key="mode",
        on_change=clear_report,
    )
    if mode == "Recording":
        upload = st.file_uploader(
            "Choose a debate recording",
            type=["mp4", "mp3", "wav"],
            help="Up to 100 MB and 20 minutes.",
            on_change=clear_report,
        )
        if os.getenv("TRANSCRIBE_ENGINE", "whisper").lower() == "google":
            st.caption(
                "Google Cloud Speech receives the audio for transcription. Clips can be up to 60 seconds."
            )
        else:
            st.caption(
                "Whisper transcribes English speech locally. The first recording downloads the speech model."
            )
        if st.button("Analyze recording", type="primary", disabled=upload is None):
            clear_report()
            try:
                with st.status("Preparing recording…") as status:

                    def update(message):
                        status.update(label=message)

                    st.session_state.report = analyze_recording(
                        upload.getbuffer(), Path(upload.name).suffix, update
                    )
                    status.update(label="Recording analyzed", state="complete")
            except RecordingError as exc:
                st.error(str(exc))
    else:
        draft = st.text_area(
            "Debate transcript",
            key="draft",
            height=170,
            on_change=clear_report,
            placeholder="Paste the words from your speech…",
        )
        duration = st.number_input(
            "Speaking duration in seconds (optional)",
            min_value=1,
            value=None,
            key="seconds",
            on_change=clear_report,
        )
        if st.button("Analyze transcript", type="primary", disabled=not draft.strip()):
            clear_report()
            try:
                st.session_state.report = analyze_transcript(draft, duration)
            except ValueError as exc:
                st.error(str(exc))
    st.button("Try a sample transcript", on_click=load_sample)
    if "report" in st.session_state:
        show_report(st.session_state.report)


if __name__ == "__main__":
    main()
