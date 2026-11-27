# ClipForge

Turn a long video into captioned, vertical (1080x1920) short clips. Runs locally on **macOS, Windows and Linux**.

Pipeline: Whisper transcription (word timestamps) -> Claude picks the best moments -> face-tracked 9:16 crop -> word-highlight captions -> MP4.

## Run from source

```bash
cd clipforge
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
clipforge-gui                    # desktop window
clipforge my_video.mp4 -n 5      # or CLI
```

ffmpeg is bundled through `imageio-ffmpeg`; nothing else to install. Python 3.10+ (the official installers include Tkinter).

## API key (optional)

Clip selection uses the Anthropic API (a few cents per long video). Set `ANTHROPIC_API_KEY`, pass `--api-key ... --save-key`, or paste it in the GUI. With no key it falls back to an offline heuristic (less smart, but free).

## Standalone apps

```bash
python packaging/build.py
```

Produces `dist/ClipForge.app` (macOS) or `dist/ClipForge/ClipForge.exe` (Windows). PyInstaller cannot cross-compile, so build on each OS; the GitHub Actions workflow `.github/workflows/clipforge-build.yml` does both and uploads the artifacts.
Unsigned builds trigger Gatekeeper/SmartScreen warnings; code signing is a later step.

## Notes

- First run downloads the Whisper model (`small` is ~460 MB). Use `--whisper tiny` for speed, `large-v3` for accuracy.
- NVIDIA GPU is used automatically on Windows/Linux when CUDA libraries are present; Apple Silicon runs on CPU.
- Only process video you own or have rights to.
- Tests: `pytest`.

## Roadmap

Speaker switching for multi-person reframing, caption style presets, YouTube URL input, scheduler export.
