import subprocess

import cv2
import pytest

from clipforge.ffmpeg_util import ffmpeg_exe
from clipforge.highlights import Clip
from clipforge.render import render_clip
from clipforge.transcribe import Word


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "in.mp4"
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=1280x720:r=24:d=4",
                    "-f", "lavfi", "-i", "sine=f=440:d=4", "-shortest", "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


def test_render_vertical_with_captions_and_audio(video, tmp_path):
    words = [Word(0.2, 0.8, "hello"), Word(0.8, 1.5, "there"), Word(1.5, 2.5, "friend")]
    out = render_clip(video, Clip(0.0, 3.0, "t"), words, tmp_path / "o" / "out.mp4", log=lambda *_: None)
    cap = cv2.VideoCapture(str(out))
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (1080, 1920)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) >= 60
    r = subprocess.run([ffmpeg_exe(), "-i", str(out)], capture_output=True, text=True)
    assert "Audio:" in r.stderr
