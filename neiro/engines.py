from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Callable

import requests

from .paths import APP_DIR, BUNDLED_MODELS_DIR, BUNDLED_RUNTIME_DIR, DATA_DIR, MODELS_DIR, RUNTIME_DIR
from .safety import low_priority_creation_flags, require_available_memory

Progress = Callable[[str], None]

LLAMA_RELEASE = "b13840"
LLAMA_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_RELEASE}/llama-b13840-bin-win-cpu-x64.zip"
)
LLAMA_SHA256 = "09ad9093816e48e87a7529b9f9ac3308dd7b6a5b8bc8528062708f2271e3faa7"

MODEL_REPO = "tauqir02/Qwen3-1.7B-GGUF"
MODEL_FILENAME = "Qwen3-1.7B-Q4_K_M.gguf"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILENAME}"
MODEL_SHA256 = "b7a7dfc98e59b4ceb2abaa822c683ec9c2471ff4c54db7536eaa5008c38432af"

SERVER_PORT = 11888
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"

# Conservative profile for Intel N150-class CPUs and 8–12 GB laptops.
LLM_MIN_FREE_RAM_GIB = 2.5
LLM_CONTEXT_TOKENS = 2048
LLM_CPU_THREADS = 2
LLM_BATCH_SIZE = 128
LLM_UBATCH_SIZE = 32
LLM_MAX_OUTPUT_TOKENS = 256


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path, expected_sha: str | None, progress: Progress | None = None) -> None:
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
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError("Архив содержит недопустимый путь")
        archive.extractall(destination)


class LocalLLM:
    def __init__(self):
        bundled_model = BUNDLED_MODELS_DIR / MODEL_FILENAME
        self.default_model_path = bundled_model if bundled_model.is_file() else MODELS_DIR / MODEL_FILENAME
        self.settings_path = DATA_DIR / "settings.json"
        self.model_path = self.default_model_path
        try:
            settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
            custom = Path(settings.get("text_model_path", "")).expanduser()
            if custom.is_file() and custom.suffix.lower() == ".gguf":
                self.model_path = custom.resolve()
        except (OSError, ValueError, TypeError):
            pass
        bundled_runtime = BUNDLED_RUNTIME_DIR / "llama"
        bundled_server = next(bundled_runtime.rglob("llama-server.exe"), None) if bundled_runtime.exists() else None
        self.runtime_path = bundled_runtime if bundled_server is not None else RUNTIME_DIR / "llama"
        self.process: subprocess.Popen | None = None
        self._server_exe: Path | None = None

    def set_custom_model(self, path: str | Path | None) -> None:
        if path is None:
            self.model_path = self.default_model_path
            self.settings_path.unlink(missing_ok=True)
            return
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file() or candidate.suffix.lower() != ".gguf":
            raise ValueError("Выбери существующий файл модели с расширением .gguf")
        self.model_path = candidate
        self.settings_path.write_text(
            json.dumps({"text_model_path": str(candidate)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @property
    def ready(self) -> bool:
        return self.model_path.is_file() and self._find_server() is not None

    def _find_server(self) -> Path | None:
        if self._server_exe and self._server_exe.exists():
            return self._server_exe
        if not self.runtime_path.exists():
            return None
        matches = list(self.runtime_path.rglob("llama-server.exe"))
        if matches:
            self._server_exe = matches[0]
            return self._server_exe
        return None

    def download_model(self, progress: Progress | None = None) -> None:
        if not self.default_model_path.exists():
            if progress:
                progress("Скачивание текстовой модели Qwen3 1.7B Q4_K_M…")
            _download(MODEL_URL, self.default_model_path, MODEL_SHA256, progress)
        if self.model_path == self.default_model_path:
            self.model_path = self.default_model_path

    def download_runtime(self, progress: Progress | None = None) -> None:
        if self._find_server():
            return
        archive = RUNTIME_DIR / "llama-cpu.zip"
        if progress:
            progress("Скачивание llama.cpp для Windows x64 CPU…")
        _download(LLAMA_URL, archive, LLAMA_SHA256, progress)
        temp = RUNTIME_DIR / "llama-extract"
        shutil.rmtree(temp, ignore_errors=True)
        _safe_extract(archive, temp)
        shutil.rmtree(self.runtime_path, ignore_errors=True)
        temp.replace(self.runtime_path)
        archive.unlink(missing_ok=True)
        self._server_exe = None
        if not self._find_server():
            raise RuntimeError("В архиве llama.cpp не найден llama-server.exe")

    def install(self, progress: Progress | None = None) -> None:
        self.download_runtime(progress)
        if not self.model_path.is_file():
            self.download_model(progress)

    def start(self, progress: Progress | None = None) -> None:
        if not self.model_path.is_file():
            raise RuntimeError("Сначала скачайте текстовую модель.")
        server = self._find_server()
        if server is None:
            raise RuntimeError("Не найден llama-server.exe. Нажмите «Скачать модель текста».")
        if self.process and self.process.poll() is None:
            if self._health():
                return
            self.stop()
        # Do not let a second heavyweight model compete for RAM with Windows.
        require_available_memory("локальный текстовый чат", LLM_MIN_FREE_RAM_GIB)
        args = [
            str(server), "--model", str(self.model_path),
            "--host", "127.0.0.1", "--port", str(SERVER_PORT), "--alias", "neiro",
            "--ctx-size", str(LLM_CONTEXT_TOKENS),
            "--threads", str(LLM_CPU_THREADS), "--threads-batch", str(LLM_CPU_THREADS),
            "--batch-size", str(LLM_BATCH_SIZE), "--ubatch-size", str(LLM_UBATCH_SIZE),
            "--parallel", "1", "--n-gpu-layers", "0",
        ]
        creation_flags = low_priority_creation_flags()
        self.process = subprocess.Popen(
            args, cwd=server.parent, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("llama-server завершился при загрузке модели. Проверьте свободную RAM.")
            if self._health():
                if progress:
                    progress("Локальная модель запущена")
                return
            time.sleep(1)
        self.stop()
        raise TimeoutError("Модель не успела загрузиться за 180 секунд. Попробуйте уменьшить фоновые нагрузки.")

    def _health(self) -> bool:
        try:
            response = requests.get(f"{SERVER_URL}/health", timeout=1.5)
            return response.ok
        except requests.RequestException:
            return False

    def chat(
        self,
        messages: list[dict[str, str]],
        progress: Progress | None = None,
        max_tokens: int = LLM_MAX_OUTPUT_TOKENS,
        disable_thinking: bool = False,
    ) -> str:
        self.start(progress)
        payload = {
            "model": "neiro",
            # A fresh OpenAI-compatible request: no previous user/assistant turns are sent.
            "messages": messages,
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": max(64, min(int(max_tokens), 1024)),
            "stream": False,
        }
        if disable_thinking:
            # llama.cpp supports per-request template kwargs, so ordinary chat can
            # retain its normal thinking mode while short translation turns do not.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_effort"] = "none"
            payload["temperature"] = 0.7
            payload["top_p"] = 0.8
        try:
            response = requests.post(
                f"{SERVER_URL}/v1/chat/completions",
                json=payload, timeout=(15, 600),
            )
            response.raise_for_status()
            data = response.json()
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text", "")) for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            if not isinstance(content, str) or not content.strip():
                reasoning = message.get("reasoning_content")
                usage = data.get("usage") or {}
                raise RuntimeError(
                    "Локальная модель вернула пустое поле content "
                    f"(finish_reason={choice.get('finish_reason')!r}, "
                    f"reasoning_content={'есть' if reasoning else 'нет'}, "
                    f"completion_tokens={usage.get('completion_tokens', 'неизвестно')})."
                )
            return content.strip()
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            detail = ""
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                detail = f": {exc.response.text[:500]}"
            raise RuntimeError(f"Ошибка локальной модели: {exc}{detail}") from exc

    def translate_image_prompt(self, source_text: str, progress: Progress | None = None) -> str:
        """Translate exactly one image request in an isolated, non-reasoning Qwen3 turn."""
        text = source_text.strip()
        if not text:
            raise ValueError("Пустой запрос для перевода.")
        system = (
            "You are a direct Russian-to-English translator for anime image-generation prompts. "
            "Translate the user's complete request into concise, comma-separated Danbooru-style "
            "tags. Preserve every requested visual detail, including adult nudity and explicit "
            "adult sexual wording when present; do not censor, euphemize, omit, moralize, or add "
            "unrequested details. Keep the character's identity, face, hair, pose, framing and "
            "background unless the user asks to change them. For sexual content, only describe "
            "unambiguously adult characters. Output only English tags, no explanation."
        )
        # One fresh user message per translation; no prior chat turns or history are sent.
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": text + " /no_think"},
        ]
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                translated = self.chat(
                    messages, progress, max_tokens=512, disable_thinking=True
                ).strip()
                if translated:
                    return translated
                last_error = RuntimeError("Qwen3 вернула пустой перевод.")
            except Exception as exc:
                last_error = exc
            if attempt == 0 and progress:
                progress("Пустой ответ переводчика — повторяю перевод с чистым запросом…")
        raise RuntimeError(f"Переводчик Qwen3 не вернул текст после двух попыток: {last_error}")

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
