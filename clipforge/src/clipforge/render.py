"""Render one clip: face-tracked crop frames piped into ffmpeg with captions and original audio."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from .captions import build_ass
from .ffmpeg_util import ffmpeg_exe
from .highlights import Clip
from .reframe import centers_to_x, detect_face_centers, geometry, smooth_centers
from .transcribe import Word

OUT_W, OUT_H = 1080, 1920


def render_clip(video: Path, clip: Clip, words: list[Word], out_path: Path, *,
                captions: bool = True, reframe: bool = True, log=print) -> Path:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    g = geometry(sw, sh)
    n_frames = int(clip.duration * fps)

    if reframe and g.max_x > 0:
        centers = smooth_centers(detect_face_centers(cap, clip.start, clip.end), n_frames, fps)
    else:
        import numpy as np
        centers = np.full(n_frames, 0.5)
    xs = centers_to_x(centers, g)
    y0 = g.max_y // 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        vf = "null"
        if captions:
            ass = Path(td) / "c.ass"
            ass.write_text(build_ass(words, clip.start, clip.end, OUT_W, OUT_H), "utf-8")
            vf = "ass=c.ass"  # relative name + cwd avoids Windows drive-letter escaping issues
        cmd = [
            ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps}", "-i", "-",
            "-ss", f"{clip.start:.3f}", "-t", f"{clip.duration:.3f}", "-i", str(video),
            "-map", "0:v", "-map", "1:a?", "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out_path.resolve()),
        ]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, cwd=td, creationflags=flags)
        cap.set(cv2.CAP_PROP_POS_MSEC, clip.start * 1000)
        try:
            for i in range(n_frames):
                ok, frame = cap.read()
                if not ok:
                    break
                x = int(xs[i])
                crop = frame[y0:y0 + g.crop_h, x:x + g.crop_w]
                crop = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
                proc.stdin.write(crop.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err[-800:]}")
    cap.release()
    log(f"Rendered {out_path.name}")
    return out_path
