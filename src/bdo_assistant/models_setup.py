from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

from .models import voice_model_path


MODEL_URL = (
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/"
    "f281eb45af861ab5e5297d23694b7d46e090c02c/ggml-tiny-q5_1.bin"
)
MODEL_SHA256 = "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7"
MODEL_SIZE_BYTES = 32_200_000


def download_voice_tiny() -> Path:
    destination = voice_model_path()
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file() and _sha256(destination) == MODEL_SHA256:
        return destination
    destination.unlink(missing_ok=True)

    temporary = destination.with_suffix(".bin.part")
    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "BDO-Ninja-Assistant/0.3"},
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            digest = hashlib.sha256()
            bytes_written = 0
            with temporary.open("wb") as target:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
                    digest.update(chunk)
                    bytes_written += len(chunk)

        if bytes_written < MODEL_SIZE_BYTES * 0.95:
            raise RuntimeError(
                f"Файл модели неполный: получено {bytes_written:,} байт."
            )
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("SHA256 модели не совпал. Файл отклонён.")

        os.replace(temporary, destination)
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
