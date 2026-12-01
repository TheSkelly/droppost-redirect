"""Locate a bundled ffmpeg binary (imageio-ffmpeg ships one per platform)."""
from __future__ import annotations

import shutil
import subprocess


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if not found:
            raise RuntimeError("ffmpeg not found. Install ffmpeg or `pip install imageio-ffmpeg`.")
        return found


def run(args: list[str], **kw) -> subprocess.CompletedProcess:
    # CREATE_NO_WINDOW keeps a console from flashing in the packaged Windows GUI.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(args, capture_output=True, text=True, creationflags=flags, **kw)
