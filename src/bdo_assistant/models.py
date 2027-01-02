from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from .paths import app_data_dir


class ModelTaskError(RuntimeError):
    pass


class ModelManager:
    """Runs exactly one optional model task in a short-lived process tree.

    Weights remain on disk. A task process loads a model, performs one request,
    writes JSON output and exits. On Windows/PyInstaller the process tree is
    monitored because the one-file bootloader may create a child process.
    """

    DEFAULT_LIMITS_MB = {"ocr": 650, "transcribe": 800}

    def __init__(
        self,
        memory_limit_mb: int | None = None,
        default_timeout: int = 120,
    ) -> None:
        if memory_limit_mb is not None and memory_limit_mb < 256:
            raise ValueError("memory_limit_mb must be at least 256")
        self.memory_limit_mb = memory_limit_mb
        self.default_timeout = max(5, default_timeout)
        self._task_lock = threading.Lock()

    @property
    def is_busy(self) -> bool:
        return self._task_lock.locked()

    @staticmethod
    def _command(task: str, payload_path: Path, result_path: Path) -> list[str]:
        arguments = [task, str(payload_path), str(result_path)]
        if getattr(sys, "frozen", False):
            return [sys.executable, "--worker", *arguments]
        return [sys.executable, "-m", "bdo_assistant.worker", *arguments]

    @staticmethod
    def _process_tree(root_pid: int) -> list[psutil.Process]:
        try:
            root = psutil.Process(root_pid)
            return [root, *root.children(recursive=True)]
        except psutil.Error:
            return []

    @classmethod
    def _apply_best_effort_limits(cls, root_pid: int) -> None:
        for worker in cls._process_tree(root_pid):
            try:
                if os.name == "nt":
                    worker.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                else:
                    worker.nice(10)
                available = worker.cpu_affinity()
                if available:
                    worker.cpu_affinity([available[-1]])
            except (psutil.Error, AttributeError, OSError):
                continue

    @classmethod
    def _tree_rss(cls, root_pid: int) -> int:
        total = 0
        for worker in cls._process_tree(root_pid):
            try:
                total += worker.memory_info().rss
            except psutil.Error:
                continue
        return total

    def run_task(
        self,
        task: str,
        payload: dict[str, Any],
        timeout: int | None = None,
    ) -> dict[str, Any]:
        if task not in self.DEFAULT_LIMITS_MB:
            raise ValueError("Unsupported model task")

        limit_mb = self.memory_limit_mb or self.DEFAULT_LIMITS_MB[task]
        limit_bytes = limit_mb * 1024 * 1024

        with self._task_lock:
            with tempfile.TemporaryDirectory(prefix="bdo-assistant-") as temp:
                temp_dir = Path(temp)
                payload_path = temp_dir / "request.json"
                result_path = temp_dir / "result.json"
                log_path = temp_dir / "worker.log"
                payload_path.write_text(
                    json.dumps(payload, ensure_ascii=False),
                    encoding="utf-8",
                )

                environment = os.environ.copy()
                for variable in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "RAYON_NUM_THREADS",
                    "CT2_INTER_THREADS",
                    "CT2_INTRA_THREADS",
                ):
                    environment[variable] = "1"
                environment["PYTHONUNBUFFERED"] = "1"
                environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
                environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

                with log_path.open("w", encoding="utf-8") as log_file:
                    process = subprocess.Popen(
                        self._command(task, payload_path, result_path),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=log_file,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=environment,
                    )

                    self._apply_best_effort_limits(process.pid)
                    deadline = time.monotonic() + (timeout or self.default_timeout)
                    peak_rss = 0

                    while process.poll() is None:
                        self._apply_best_effort_limits(process.pid)
                        current_rss = self._tree_rss(process.pid)
                        peak_rss = max(peak_rss, current_rss)

                        if current_rss > limit_bytes:
                            self._terminate_tree(process.pid)
                            raise ModelTaskError(
                                f"Задача остановлена: дерево процесса превысило "
                                f"лимит {limit_mb} МБ."
                            )
                        if time.monotonic() > deadline:
                            self._terminate_tree(process.pid)
                            raise ModelTaskError(
                                f"Задача {task} превысила лимит времени "
                                f"{timeout or self.default_timeout} секунд."
                            )
                        time.sleep(0.2)

                    process.wait()

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                if process.returncode != 0:
                    detail = log_text.strip() or "Рабочий процесс завершился с ошибкой."
                    raise ModelTaskError(detail[-3000:])
                if not result_path.is_file():
                    detail = log_text.strip()
                    raise ModelTaskError(
                        detail[-3000:] or "Рабочий процесс не вернул файл результата."
                    )

                try:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ModelTaskError("Рабочий процесс вернул некорректный ответ.") from exc

                if not result.get("ok"):
                    raise ModelTaskError(str(result.get("error") or "Ошибка модели."))

                result["peak_tree_rss_mb"] = round(peak_rss / (1024 * 1024), 1)
                result["memory_limit_mb"] = limit_mb
                result["worker_unloaded"] = True
                return result

    @classmethod
    def _terminate_tree(cls, root_pid: int) -> None:
        processes = cls._process_tree(root_pid)
        for worker in reversed(processes):
            try:
                worker.terminate()
            except psutil.Error:
                continue
        _gone, alive = psutil.wait_procs(processes, timeout=1.5)
        for worker in alive:
            try:
                worker.kill()
            except psutil.Error:
                continue


def voice_model_path() -> Path:
    return app_data_dir() / "models" / "faster-whisper-tiny"
