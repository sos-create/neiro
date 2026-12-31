from __future__ import annotations

import os
import sys
from pathlib import Path


def data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if base:
        root = Path(base)
    else:
        root = Path.home() / ".local" / "share"
    path = root / "Neiro"
    path.mkdir(parents=True, exist_ok=True)
    return path


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_DIR = app_dir()
BUNDLED_MODELS_DIR = APP_DIR / "models"
BUNDLED_RUNTIME_DIR = APP_DIR / "runtime"

DATA_DIR = data_dir()
MODELS_DIR = DATA_DIR / "models"
RUNTIME_DIR = DATA_DIR / "runtime"
ATTACHMENTS_DIR = DATA_DIR / "attachments"
GENERATED_DIR = DATA_DIR / "generated"

for directory in (MODELS_DIR, RUNTIME_DIR, ATTACHMENTS_DIR, GENERATED_DIR):
    directory.mkdir(parents=True, exist_ok=True)
