"""Build a standalone ClipForge app with PyInstaller (run on the target OS).

  macOS:   python packaging/build.py   -> dist/ClipForge.app
  Windows: python packaging/build.py   -> dist/ClipForge/ClipForge.exe
PyInstaller cannot cross-compile, so build each platform on its own OS (CI does this).
"""
import sys
from pathlib import Path

import PyInstaller.__main__

root = Path(__file__).resolve().parent.parent
entry = root / "packaging" / "entry.py"
args = [
    str(entry), "--name", "ClipForge", "--windowed", "--noconfirm", "--clean",
    "--paths", str(root / "src"),
    "--collect-all", "faster_whisper", "--collect-all", "ctranslate2",
    "--collect-all", "imageio_ffmpeg", "--collect-data", "cv2",
    "--hidden-import", "tkinter",
    "--distpath", str(root / "dist"), "--workpath", str(root / "build"),
]
if sys.platform == "darwin":
    args += ["--osx-bundle-identifier", "app.clipforge"]
PyInstaller.__main__.run(args)
