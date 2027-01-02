from __future__ import annotations

import argparse
import os
from pathlib import Path

from .paths import model_dir


def download_voice_tiny() -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Голосовой модуль не установлен. Установи сборку с voice dependencies."
        ) from exc

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    destination = model_dir() / "faster-whisper-tiny"
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="Systran/faster-whisper-tiny",
        local_dir=str(destination),
    )
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download optional local models.")
    parser.add_argument("action", choices=("download",))
    parser.add_argument("model", choices=("voice-tiny",))
    args = parser.parse_args(argv)
    if args.action == "download" and args.model == "voice-tiny":
        destination = download_voice_tiny()
        print("Модель сохранена:", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
