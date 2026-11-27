"""Speech to text with word-level timestamps (faster-whisper, CPU or GPU)."""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .ffmpeg_util import ffmpeg_exe, run


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]


def extract_audio(video: Path, out_wav: Path) -> None:
    r = run([ffmpeg_exe(), "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)])
    if r.returncode != 0:
        raise RuntimeError(f"Audio extraction failed:\n{r.stderr[-800:]}")


def transcribe(video: Path, model_size: str = "small", log=print) -> list[Segment]:
    from faster_whisper import WhisperModel

    log(f"Loading Whisper model '{model_size}' (first run downloads it)...")
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "audio.wav"
        extract_audio(video, wav)
        log("Transcribing...")
        raw, info = model.transcribe(str(wav), word_timestamps=True, vad_filter=True)
        segs: list[Segment] = []
        for s in raw:
            words = [Word(w.start, w.end, w.word.strip()) for w in (s.words or []) if w.word.strip()]
            segs.append(Segment(s.start, s.end, s.text.strip(), words))
    log(f"Transcribed {len(segs)} segments ({info.language}).")
    return segs
