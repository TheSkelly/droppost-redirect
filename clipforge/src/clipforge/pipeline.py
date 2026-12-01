"""End-to-end: video in, captioned vertical clips out."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import Settings
from .highlights import pick_clips
from .render import render_clip
from .transcribe import transcribe


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")[:40] or "clip"


def video_duration(video: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return frames / fps


def run(video: Path, out_dir: Path, settings: Settings, log=print, progress=lambda f: None) -> list[Path]:
    video = Path(video)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = video_duration(video)
    progress(0.02)
    segments = transcribe(video, settings.whisper_model, log)
    progress(0.3)
    words = [w for s in segments for w in s.words]
    clips = pick_clips(segments, duration, api_key=settings.anthropic_api_key, model=settings.llm_model,
                       n=settings.clip_count, lo=settings.min_seconds, hi=settings.max_seconds, log=log)
    if not clips:
        log("No clips found.")
        return []
    log(f"Selected {len(clips)} clips.")
    (out_dir / "clips.json").write_text(json.dumps(
        [c.__dict__ for c in clips], indent=2), "utf-8")
    outputs = []
    for i, c in enumerate(clips, 1):
        name = f"{video.stem}_{i:02d}_{_slug(c.title)}.mp4"
        outputs.append(render_clip(video, c, words, out_dir / name,
                                   captions=settings.captions, reframe=settings.reframe, log=log))
        progress(0.3 + 0.7 * i / len(clips))
    return outputs
