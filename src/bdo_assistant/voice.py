from __future__ import annotations

import wave
from pathlib import Path
from typing import Any


class PushToTalkRecorder:
    """Records only while the UI button is held; audio stays in memory until release."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._stream: Any | None = None
        self._chunks: list[bytes] = []
        self._frames = 0

    @property
    def is_recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self.is_recording:
            return
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Голосовой ввод не установлен. Выполни: pip install -e .[voice]"
            ) from exc

        self._chunks = []
        self._frames = 0

        def callback(indata, frame_count, _time_info, status) -> None:
            if status:
                return
            self._chunks.append(indata.tobytes())
            self._frames += int(frame_count)

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
            callback=callback,
        )
        try:
            self._stream.start()
        except Exception:
            self._stream.close()
            self._stream = None
            raise

    def stop(self, output_path: str | Path) -> Path:
        if not self.is_recording:
            raise RuntimeError("Запись не была запущена.")
        stream = self._stream
        self._stream = None
        try:
            stream.stop()
        finally:
            stream.close()

        if not self._chunks or self._frames < self.sample_rate // 3:
            self._chunks.clear()
            raise RuntimeError("Запись слишком короткая. Удерживай кнопку немного дольше.")

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(destination), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(self.sample_rate)
            audio.writeframes(b"".join(self._chunks))
        self._chunks.clear()
        self._frames = 0
        return destination
