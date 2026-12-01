import numpy as np

from clipforge.captions import build_ass, _ts
from clipforge.highlights import _extract_json, heuristic_clips, snap_and_validate
from clipforge.reframe import centers_to_x, geometry, smooth_centers
from clipforge.transcribe import Segment, Word


def segs():
    out = []
    for i in range(40):
        t = i * 5.0
        out.append(Segment(t, t + 5, f"Why is this the biggest mistake? number {i}!",
                           [Word(t, t + 2.5, "Why"), Word(t + 2.5, t + 5, "mistake")]))
    return out


def test_ts():
    assert _ts(3661.5) == "1:01:01.50"


def test_ass_relative_times_and_highlight():
    words = [Word(10.0, 10.5, "hello"), Word(10.5, 11.0, "world"), Word(50, 51, "late")]
    ass = build_ass(words, 10.0, 12.0)
    assert "Dialogue: 0,0:00:00.00,0:00:00.50" in ass
    assert "LATE" not in ass
    assert ass.count("Dialogue") == 2


def test_extract_json_with_prose():
    assert _extract_json('sure! [{"start":1,"end":2}] done')[0]["start"] == 1


def test_snap_validate_drops_short_overlap_and_clamps():
    raw = [
        {"start": 0, "end": 40, "score": 90},
        {"start": 10, "end": 50, "score": 80},      # overlaps best
        {"start": 100, "end": 105, "score": 99},    # too short
        {"start": 120, "end": 400, "score": 70},    # too long -> capped
    ]
    clips = snap_and_validate(raw, segs(), 200.0, 20, 75, 5)
    assert [(round(c.start), round(c.end)) for c in clips] == [(0, 40), (120, 195)]


def test_heuristic_nonoverlapping():
    clips = heuristic_clips(segs(), 200.0, 20, 60, 3)
    assert 1 <= len(clips) <= 3
    for a in clips:
        for b in clips:
            if a is not b:
                assert a.end <= b.start or a.start >= b.end


def test_geometry_landscape_and_portrait():
    g = geometry(1920, 1080)
    assert (g.crop_w, g.crop_h) == (608, 1080)
    p = geometry(1080, 1920)
    assert p.max_x == 0 and p.crop_h <= 1920


def test_smoothing_holds_gaps_and_damps_jitter():
    samples = [(0.0, 0.5), (0.33, None), (0.66, 0.5), (1.0, 0.52)]
    c = smooth_centers(samples, 60, 30)
    assert len(c) == 60 and np.all(np.abs(c - 0.5) < 0.05)
    assert np.all(np.diff(c) < 0.02)
    assert np.all(smooth_centers([(0, None)], 10, 30) == 0.5)


def test_centers_to_x_clamped():
    g = geometry(1920, 1080)
    x = centers_to_x(np.array([0.0, 0.5, 1.0]), g)
    assert x[0] == 0 and x[2] == g.max_x and 0 < x[1] < g.max_x
