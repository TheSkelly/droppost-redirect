"""Generate word-highlight ASS subtitles (TikTok-style) from word timestamps."""
from __future__ import annotations

from .transcribe import Word

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,2,2,80,80,{mv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
HILITE = r"{\c&H0000FFFF&}"   # yellow (BGR)
NORMAL = r"{\c&H00FFFFFF&}"


def _ts(t: float) -> str:
    t = max(t, 0.0)
    cs = int(round(t * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def build_ass(words: list[Word], clip_start: float, clip_end: float,
              width: int = 1080, height: int = 1920, per_line: int = 3) -> str:
    """Words are in source-video time; output times are relative to clip_start."""
    ws = [w for w in words if w.end > clip_start and w.start < clip_end]
    out = [HEADER.format(w=width, h=height, fs=int(height * 0.052), mv=int(height * 0.2))]
    for i in range(0, len(ws), per_line):
        chunk = ws[i:i + per_line]
        for k, cur in enumerate(chunk):
            start = max(cur.start, clip_start) - clip_start
            nxt = chunk[k + 1].start if k + 1 < len(chunk) else cur.end
            end = min(max(nxt, cur.end), clip_end) - clip_start
            if end <= start:
                end = start + 0.05
            text = " ".join(
                (HILITE if j == k else NORMAL) + _esc(w.text.upper()) for j, w in enumerate(chunk))
            out.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Default,,0,0,0,,{text}")
    return "\n".join(out) + "\n"
