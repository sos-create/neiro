from __future__ import annotations

import os
from pathlib import Path


def app_data_dir() -> Path:
    override = os.environ.get("BDO_ASSISTANT_HOME")
    if override:
        root = Path(override).expanduser()
    elif os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        root = root / "BDONinjaAssistant"
    else:
        root = Path.home() / ".local" / "share" / "BDONinjaAssistant"
    root.mkdir(parents=True, exist_ok=True)
    return root


def model_dir() -> Path:
    path = app_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def snapshot_dir() -> Path:
    path = app_data_dir() / "snapshots"
    path.mkdir(parents=True, exist_ok=True)
    return path
