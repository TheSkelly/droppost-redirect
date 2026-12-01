from __future__ import annotations

import argparse
from pathlib import Path

from .config import Settings
from .pipeline import run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="clipforge", description="Turn a long video into vertical captioned clips.")
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--out", type=Path, default=None, help="output folder (default: <video>_clips)")
    p.add_argument("-n", "--count", type=int)
    p.add_argument("--whisper", help="tiny|base|small|medium|large-v3")
    p.add_argument("--no-captions", action="store_true")
    p.add_argument("--no-reframe", action="store_true")
    p.add_argument("--api-key", help="Anthropic API key (or set ANTHROPIC_API_KEY)")
    p.add_argument("--save-key", action="store_true", help="store the API key in your user config")
    a = p.parse_args(argv)

    s = Settings.load()
    if a.api_key:
        s.anthropic_api_key = a.api_key
        if a.save_key:
            s.save()
    if a.count:
        s.clip_count = a.count
    if a.whisper:
        s.whisper_model = a.whisper
    s.captions = not a.no_captions
    s.reframe = not a.no_reframe

    out = a.out or a.video.with_name(a.video.stem + "_clips")
    files = run(a.video, out, s)
    print(f"\nDone. {len(files)} clips in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
