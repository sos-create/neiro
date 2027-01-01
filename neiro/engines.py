from __future__ import annotations

import hashlib
import shutil
import time
import zipfile
from pathlib import Path
from typing import Callable

import requests

Progress = Callable[[str], None]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(
    url: str,
    destination: Path,
    expected_sha: str | None,
    progress: Progress | None = None,
) -> None:
    """Download with resume support, a temporary part file and optional SHA256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    response = requests.get(url, headers=headers, stream=True, timeout=(20, 120))
    response.raise_for_status()
    append = offset > 0 and response.status_code == 206
    if offset and not append:
        offset = 0
    total_header = response.headers.get("Content-Length")
    total = (int(total_header) + offset) if total_header and total_header.isdigit() else 0
    mode = "ab" if append else "wb"
    downloaded = offset
    last_report = 0.0
    with part.open(mode) as stream:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            stream.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if progress and now - last_report >= 0.5:
                label = f"{downloaded / 1024**3:.2f} ГБ"
                if total:
                    label += f" / {total / 1024**3:.2f} ГБ ({downloaded * 100 // total}%)"
                progress(label)
                last_report = now
    response.close()
    part.replace(destination)
    if expected_sha:
        actual = _sha256(destination)
        if actual.lower() != expected_sha.lower():
            destination.unlink(missing_ok=True)
            raise RuntimeError(
                f"Контрольная сумма файла не совпала. Ожидалась {expected_sha}, получена {actual}."
            )
    if progress:
        progress("Загрузка завершена")


def _safe_extract(archive_path: Path, destination: Path) -> None:
    """Extract a zip only when every file remains inside the destination."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError("Архив содержит недопустимый путь")
        archive.extractall(destination)
