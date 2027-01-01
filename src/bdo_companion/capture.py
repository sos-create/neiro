from __future__ import annotations

import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable, Protocol


class CaptureError(RuntimeError):
    """Raised when an external desktop capture backend cannot be started."""


@dataclass(frozen=True, slots=True)
class CaptureSettings:
    fps: int = 30
    monitor_index: int = 0
    backend: str = "auto"

    def __post_init__(self) -> None:
        if not 1 <= self.fps <= 60:
            raise ValueError("fps must be between 1 and 60")
        if not 0 <= self.monitor_index <= 15:
            raise ValueError("monitor_index must be between 0 and 15")
        if self.backend not in {"auto", "dxcam", "mss"}:
            raise ValueError("backend must be 'auto', 'dxcam' or 'mss'")


class _CaptureSource(Protocol):
    name: str

    def open(self) -> None: ...
    def read(self) -> Any | None: ...
    def close(self) -> None: ...


class _DxcamSource:
    name = "DXcam / DXGI"

    def __init__(self, monitor_index: int, fps: int) -> None:
        self.monitor_index = monitor_index
        self.fps = fps
        self.camera: Any | None = None

    def open(self) -> None:
        try:
            import dxcam
        except ImportError as exc:
            raise CaptureError("DXcam is not installed") from exc

        self.camera = dxcam.create(
            output_idx=self.monitor_index,
            output_color="RGB",
        )
        if self.camera is None:
            raise CaptureError("DXcam could not create a capture device")
        self.camera.start(target_fps=self.fps, video_mode=True)

    def read(self) -> Any | None:
        if self.camera is None:
            return None
        return self.camera.get_latest_frame()

    def close(self) -> None:
        if self.camera is not None:
            with suppress(Exception):
                self.camera.stop()
            self.camera = None


class _MssSource:
    name = "MSS"

    def __init__(self, monitor_index: int) -> None:
        self.monitor_index = monitor_index
        self.sct: Any | None = None
        self.bounds: dict[str, int] | None = None

    def open(self) -> None:
        try:
            import mss
        except ImportError as exc:
            raise CaptureError("MSS is not installed") from exc

        self.sct = mss.mss()
        monitors = self.sct.monitors
        # MSS index 0 is the virtual desktop; 1 is the primary display.
        selected = self.monitor_index + 1
        if selected >= len(monitors):
            self.close()
            raise CaptureError(
                f"Monitor {self.monitor_index + 1} was not found; "
                f"available physical monitors: {max(0, len(monitors) - 1)}"
            )
        self.bounds = monitors[selected]

    def read(self) -> Any | None:
        if self.sct is None or self.bounds is None:
            return None

        import numpy as np

        shot = self.sct.grab(self.bounds)
        bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape(
            (shot.height, shot.width, 4)
        )
        # The GUI consumes RGB888 frames. Copy so MSS can reuse its buffers.
        return np.ascontiguousarray(bgra[:, :, :3][:, :, ::-1])

    def close(self) -> None:
        if self.sct is not None:
            self.sct.close()
            self.sct = None
        self.bounds = None


class ScreenCaptureService:
    """Captures the desktop only; it never sends input to the game.

    The worker stores a single latest frame instead of emitting an unbounded
    stream of UI events. If the GUI is slow, old frames are overwritten.
    """

    def __init__(
        self,
        settings: CaptureSettings | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings or CaptureSettings()
        self._on_error = on_error
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_frame: Any | None = None
        self._fps = 0.0
        self._backend_used = "—"

    @property
    def latest_frame(self) -> Any | None:
        with self._frame_lock:
            return self._latest_frame

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def backend_used(self) -> str:
        return self._backend_used

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="desktop-capture",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is not None and not thread.is_alive():
            self._thread = None
        with self._frame_lock:
            self._latest_frame = None
        self._fps = 0.0
        self._backend_used = "—"

    def _open_source(self) -> _CaptureSource:
        if self.settings.backend == "mss":
            source = _MssSource(self.settings.monitor_index)
            source.open()
            return source

        if self.settings.backend == "dxcam":
            source = _DxcamSource(self.settings.monitor_index, self.settings.fps)
            source.open()
            return source

        # Automatic mode prefers DXGI capture on Windows, then falls back
        # to a straightforward desktop screenshot backend.
        dx_source = _DxcamSource(self.settings.monitor_index, self.settings.fps)
        try:
            dx_source.open()
            return dx_source
        except Exception:  # noqa: BLE001 - any DXGI failure should try the safe MSS fallback
            dx_source.close()

        mss_source = _MssSource(self.settings.monitor_index)
        mss_source.open()
        return mss_source

    def _run(self) -> None:
        source: _CaptureSource | None = None
        try:
            source = self._open_source()
            self._backend_used = source.name
            interval = 1.0 / self.settings.fps
            window_start = time.perf_counter()
            frame_count = 0

            while not self._stop_event.is_set():
                cycle_start = time.perf_counter()
                frame = source.read()
                if frame is not None:
                    # Own the frame so backend buffers cannot mutate it
                    # while the GUI is painting.
                    with self._frame_lock:
                        self._latest_frame = frame.copy()
                    frame_count += 1

                now = time.perf_counter()
                elapsed = now - window_start
                if elapsed >= 1.0:
                    self._fps = frame_count / elapsed
                    frame_count = 0
                    window_start = now

                remaining = interval - (time.perf_counter() - cycle_start)
                if remaining > 0:
                    self._stop_event.wait(remaining)

        except Exception as exc:  # noqa: BLE001 - report worker failures to the UI boundary
            if self._on_error is not None:
                self._on_error(str(exc))
        finally:
            if source is not None:
                with suppress(Exception):
                    source.close()
