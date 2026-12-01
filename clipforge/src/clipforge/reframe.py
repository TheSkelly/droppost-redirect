"""Face-following 9:16 crop path. Pure smoothing logic is separated for testing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CropGeometry:
    src_w: int
    src_h: int
    crop_w: int
    crop_h: int

    @property
    def max_x(self) -> int:
        return self.src_w - self.crop_w

    @property
    def max_y(self) -> int:
        return self.src_h - self.crop_h


def geometry(src_w: int, src_h: int, ratio: float = 9 / 16) -> CropGeometry:
    if src_w / src_h > ratio:
        cw, ch = int(round(src_h * ratio)) // 2 * 2, src_h
    else:
        cw, ch = src_w, int(round(src_w / ratio)) // 2 * 2
    return CropGeometry(src_w, src_h, cw, ch)


def smooth_centers(samples: list[tuple[float, float | None]], n_frames: int, fps: float,
                   deadband: float = 0.03, alpha: float = 0.12) -> np.ndarray:
    """samples: (time_sec, normalized face center x in 0..1 or None).
    Returns a per-frame normalized center, held through gaps and damped to avoid jitter."""
    if n_frames <= 0:
        return np.zeros(0)
    known = [(t, c) for t, c in samples if c is not None]
    if not known:
        return np.full(n_frames, 0.5)
    ts = np.array([k[0] for k in known])
    cs = np.array([k[1] for k in known])
    if len(cs) >= 5:  # median filter kills single-frame detection glitches
        pad = np.pad(cs, 2, mode="edge")
        cs = np.array([np.median(pad[i:i + 5]) for i in range(len(cs))])
    target = np.interp(np.arange(n_frames) / fps, ts, cs)
    out = np.empty(n_frames)
    cur = target[0]
    for i, tgt in enumerate(target):
        if abs(tgt - cur) > deadband:
            cur += alpha * (tgt - cur)
        out[i] = cur
    return out


def centers_to_x(centers: np.ndarray, g: CropGeometry) -> np.ndarray:
    x = centers * g.src_w - g.crop_w / 2
    return np.clip(np.round(x), 0, g.max_x).astype(int)


def detect_face_centers(cap, start: float, end: float, sample_fps: float = 3.0):
    """Sample frames with OpenCV's bundled Haar cascade; returns [(t_rel, cx_norm|None)]."""
    import cv2

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    samples: list[tuple[float, float | None]] = []
    t = start
    while t < end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        small_w = 480
        scale = small_w / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # largest face
            samples.append((t - start, (x + w / 2) / gray.shape[1]))
        else:
            samples.append((t - start, None))
        t += 1.0 / sample_fps
    return samples
