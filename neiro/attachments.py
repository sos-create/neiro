from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import requests

from .paths import ATTACHMENTS_DIR

MAX_IMAGE_BYTES = 30 * 1024 * 1024
MIME_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
}


def download_image_from_url(url: str) -> Path:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ValueError("Нужна прямая ссылка http:// или https:// на файл изображения.")
    response = requests.get(
        url.strip(),
        stream=True,
        allow_redirects=True,
        timeout=(15, 45),
        headers={"User-Agent": "Neiro/0.1 image downloader"},
    )
    response.raise_for_status()
    mime = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    extension = MIME_EXTENSIONS.get(mime)
    if not extension:
        response.close()
        raise ValueError("Ссылка не вернула поддерживаемый формат изображения.")
    content_length = response.headers.get("Content-Length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_IMAGE_BYTES:
        response.close()
        raise ValueError("Изображение превышает ограничение 30 МБ.")
    target = ATTACHMENTS_DIR / f"{uuid4().hex}{extension}"
    temp = target.with_suffix(target.suffix + ".part")
    size = 0
    try:
        with temp.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_IMAGE_BYTES:
                    raise ValueError("Изображение превышает ограничение 30 МБ.")
                stream.write(chunk)
        if size == 0:
            raise ValueError("Сервер вернул пустой файл.")
        temp.replace(target)
        return target
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    finally:
        response.close()
