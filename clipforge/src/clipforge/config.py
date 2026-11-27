"""User settings stored in a per-user JSON file (works on macOS, Windows, Linux)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


def config_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "clipforge"


@dataclass
class Settings:
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    whisper_model: str = "small"
    clip_count: int = 5
    min_seconds: int = 20
    max_seconds: int = 75
    captions: bool = True
    reframe: bool = True

    @classmethod
    def load(cls) -> "Settings":
        path = config_dir() / "settings.json"
        s = cls()
        if path.exists():
            try:
                data = json.loads(path.read_text("utf-8"))
                for k, v in data.items():
                    if hasattr(s, k):
                        setattr(s, k, v)
            except (OSError, ValueError):
                pass
        s.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", s.anthropic_api_key)
        return s

    def save(self) -> None:
        d = config_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / "settings.json"
        path.write_text(json.dumps(asdict(self), indent=2), "utf-8")
        try:
            path.chmod(0o600)  # no-op on Windows; protects the key on macOS/Linux
        except OSError:
            pass
