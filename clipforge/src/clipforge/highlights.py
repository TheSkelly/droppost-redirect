"""Pick the best short-form clip ranges: LLM-based, with an offline heuristic fallback."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .transcribe import Segment


@dataclass
class Clip:
    start: float
    end: float
    title: str = ""
    hook: str = ""
    score: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start


PROMPT = """You are an expert short-form video editor (TikTok, Reels, Shorts).
Below is a timestamped transcript of a long video. Pick the {n} best self-contained moments
to turn into clips. Each clip must:
- run between {lo} and {hi} seconds
- start on a strong hook and end on a complete thought (never mid-sentence)
- not overlap other clips
Return ONLY a JSON array, no prose, ordered best first:
[{{"start": <seconds>, "end": <seconds>, "title": "<short title>", "hook": "<opening line>", "score": <0-100>}}]

Transcript:
{transcript}
"""


def format_transcript(segments: list[Segment]) -> str:
    return "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in segments)


def _extract_json(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise ValueError("No JSON array in model response")
    data = json.loads(m.group(0))
    if not isinstance(data, list):
        raise ValueError("Expected a JSON array")
    return data


def snap_and_validate(raw: list[dict], segments: list[Segment], duration: float,
                      lo: float, hi: float, n: int) -> list[Clip]:
    """Clamp to video, snap edges to segment boundaries, enforce length, drop overlaps."""
    starts = [s.start for s in segments]
    ends = [s.end for s in segments]
    clips: list[Clip] = []
    for item in raw:
        try:
            st, en = float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if starts:
            st = min(starts, key=lambda x: abs(x - st))
            en = min(ends, key=lambda x: abs(x - en))
        st, en = max(0.0, st), min(duration, en)
        if en - st > hi:
            en = st + hi
        if en - st < lo:
            continue
        clips.append(Clip(st, en, str(item.get("title", "")), str(item.get("hook", "")),
                          int(item.get("score", 0) or 0)))
    clips.sort(key=lambda c: -c.score)
    chosen: list[Clip] = []
    for c in clips:
        if all(c.end <= k.start or c.start >= k.end for k in chosen):
            chosen.append(c)
        if len(chosen) >= n:
            break
    return sorted(chosen, key=lambda c: c.start)


def heuristic_clips(segments: list[Segment], duration: float, lo: float, hi: float, n: int) -> list[Clip]:
    """No-API fallback: score windows by speech density and engagement cues."""
    if not segments:
        return []
    target = (lo + hi) / 2
    cands: list[Clip] = []
    for i, s in enumerate(segments):
        j, end = i, s.end
        while j + 1 < len(segments) and segments[j].end - s.start < target:
            j += 1
        end = segments[j].end
        if end - s.start < lo:
            continue
        text = " ".join(x.text for x in segments[i:j + 1])
        words = len(text.split())
        cues = text.count("?") + text.count("!") + len(re.findall(
            r"\b(secret|mistake|never|always|why|how|biggest|stop|truth)\b", text, re.I))
        score = int(min(100, 40 + 60 * (words / max(end - s.start, 1)) / 4 + 3 * cues))
        cands.append(Clip(s.start, min(end, s.start + hi), title=text[:40], hook=segments[i].text, score=score))
    cands.sort(key=lambda c: -c.score)
    chosen: list[Clip] = []
    for c in cands:
        if all(c.end <= k.start or c.start >= k.end for k in chosen):
            chosen.append(c)
        if len(chosen) >= n:
            break
    return sorted(chosen, key=lambda c: c.start)


def pick_clips(segments: list[Segment], duration: float, *, api_key: str, model: str,
               n: int = 5, lo: float = 20, hi: float = 75, log=print) -> list[Clip]:
    if api_key:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model=model, max_tokens=2000,
                messages=[{"role": "user", "content": PROMPT.format(
                    n=n, lo=int(lo), hi=int(hi), transcript=format_transcript(segments))}],
            )
            raw = _extract_json("".join(b.text for b in msg.content if getattr(b, "text", None)))
            clips = snap_and_validate(raw, segments, duration, lo, hi, n)
            if clips:
                return clips
            log("LLM returned no usable clips; using heuristic fallback.")
        except Exception as e:  # network, auth, bad JSON: never lose the run
            log(f"LLM selection failed ({e}); using heuristic fallback.")
    else:
        log("No Anthropic API key set; using offline heuristic clip selection.")
    return heuristic_clips(segments, duration, lo, hi, n)
