"""Getting audio in: strict YouTube URL handling and downloading."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import yt_dlp

from .config import settings

_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "www.youtube-nocookie.com"}


# Whole phrases only: "503 Service Unavailable" and "unable to download page" are worth a retry.
_HOPELESS = re.compile(r"private video|video (is )?(unavailable|not available|private)|been removed|copyright|"
                       r"members[- ]only|confirm your age|age[- ]restricted|in your country|unsupported url", re.I)


class PermanentError(RuntimeError):
    """Retrying will not help (private video, too long, not audio ...)."""


@dataclass(slots=True)
class Download:
    path: Path
    title: str


def youtube_id(url: str) -> str:
    """The 11-character video ID. Anything that is not a YouTube video link raises ValueError.

    Only the ID is kept and a clean URL is rebuilt from it, so the downloader never sees user-controlled hosts.
    """
    u = urlsplit(url.strip())
    host, parts = (u.hostname or "").lower(), [p for p in u.path.split("/") if p]
    vid = ""
    if u.scheme in ("http", "https"):
        if host == "youtu.be" and parts:
            vid = parts[0]
        elif host in _HOSTS:
            if parts and parts[0] in ("shorts", "live", "embed", "v") and len(parts) > 1:
                vid = parts[1]
            elif parts == ["watch"]:
                vid = parse_qs(u.query).get("v", [""])[0]
    if not _ID.fullmatch(vid):
        raise ValueError("not a YouTube video link")
    return vid


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def download_youtube(video_id: str, folder: Path) -> Download:
    limit = settings().max_audio_minutes * 60

    def check(info: dict, *, incomplete: bool) -> str | None:
        if info.get("is_live"):
            return "live streams cannot be indexed until they end"
        if (info.get("duration") or 0) > limit:
            return f"longer than the {settings().max_audio_minutes}-minute limit"
        return None

    opts = {
        # Speech models listen at 16 kHz, so a small stream loses nothing and downloads faster.
        # No re-encoding step either: ffmpeg decodes whatever arrives.
        "format": "bestaudio[abr<=80]/bestaudio/best",
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True,
        "retries": 5, "fragment_retries": 5, "concurrent_fragment_downloads": 4, "socket_timeout": 20,
        "match_filter": check,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(watch_url(video_id), download=True)
            path = Path(ydl.prepare_filename(info)) if info else None
    except yt_dlp.utils.DownloadError as e:
        msg = str(e).removeprefix("ERROR: ").split(" (caused by")[0].split("; please report")[0][:300]
        if _HOPELESS.search(msg):
            raise PermanentError(msg) from e
        raise RuntimeError(msg) from e                       # network trouble and the like: worth another try
    if path is None or not path.exists():
        raise PermanentError(check(info or {}, incomplete=False) or "the video could not be downloaded")
    return Download(path, info.get("title") or video_id)
