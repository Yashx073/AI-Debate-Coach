"""Optional, user-initiated searches using transcript keywords."""

import os
import re
from html import unescape

import requests
from youtube_transcript_api import YouTubeTranscriptApi, YouTubeTranscriptApiException


class _CaptionSession(requests.Session):
    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", 5)
        return super().request(method, url, **kwargs)


def search_videos(queries, max_results=5):
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        return []
    response = requests.get(
        "https://www.googleapis.com/youtube/v3/search",
        params={
            "key": key,
            "q": " ".join(queries)[:200] or "public speaking tips",
            "part": "snippet",
            "type": "video",
            "maxResults": max_results,
        },
        timeout=10,
    )
    response.raise_for_status()
    items = []
    for item in response.json().get("items", []):
        video_id = item["id"]["videoId"]
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            items.append(
                {
                    "video_id": video_id,
                    "title": unescape(item["snippet"]["title"]),
                    "channel": unescape(item["snippet"]["channelTitle"]),
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                }
            )
    return items


def best_timestamps(video_id, keywords, top_k=3):
    terms = [re.escape(word) for word in keywords if word]
    if not terms or top_k <= 0:
        return []
    pattern = re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.IGNORECASE)
    try:
        with _CaptionSession() as session:
            captions = YouTubeTranscriptApi(http_client=session).fetch(video_id, languages=["en"])
    except (YouTubeTranscriptApiException, requests.RequestException):
        return []
    return sorted({int(segment.start) for segment in captions if pattern.search(segment.text)})[
        :top_k
    ]
