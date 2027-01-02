from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image


def _screen_region(x: float, y: float) -> str:
    if y < 0.18:
        return "верхняя панель"
    if y > 0.82:
        return "нижняя панель"
    if x < 0.22:
        return "левая часть"
    if x > 0.78:
        return "правая часть"
    return "центр"


def run_ocr(payload: dict[str, Any]) -> dict[str, Any]:
    image_path = Path(str(payload.get("image_path", "")))
    if not image_path.is_file():
        raise RuntimeError("Файл снимка не найден.")
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise RuntimeError(
            "OCR-модуль не установлен. Выполни: pip install -e .[vision]"
        ) from exc

    with Image.open(image_path) as image:
        width, height = image.size

    engine = RapidOCR()
    output = engine(str(image_path))
    rows = output[0] if isinstance(output, tuple) else output
    lines: list[dict[str, Any]] = []
    for row in rows or []:
        try:
            text = str(row[1]).strip()
            confidence = float(row[2])
            points = row[0]
            x = sum(float(point[0]) for point in points) / len(points)
            y = sum(float(point[1]) for point in points) / len(points)
        except (IndexError, TypeError, ValueError, ZeroDivisionError):
            continue
        if text:
            normalized_x = max(0.0, min(1.0, x / max(width, 1)))
            normalized_y = max(0.0, min(1.0, y / max(height, 1)))
            lines.append(
                {
                    "text": text,
                    "confidence": confidence,
                    "x": round(normalized_x, 3),
                    "y": round(normalized_y, 3),
                    "region": _screen_region(normalized_x, normalized_y),
                }
            )
    return {
        "ok": True,
        "lines": lines,
        "text": "\n".join(line["text"] for line in lines),
        "image_size": [width, height],
    }


def run_transcription(payload: dict[str, Any]) -> dict[str, Any]:
    audio_path = Path(str(payload.get("audio_path", "")))
    model_path = Path(str(payload.get("model_path", "")))
    if not audio_path.is_file():
        raise RuntimeError("Запись с микрофона не найдена.")
    if not (model_path / "model.bin").is_file():
        raise RuntimeError(
            "Локальная модель речи не установлена. Сначала скачай voice-tiny."
        )
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Голосовой модуль не установлен. Выполни: pip install -e .[voice]"
        ) from exc

    model = WhisperModel(
        str(model_path),
        device="cpu",
        compute_type="int8",
        cpu_threads=1,
        num_workers=1,
    )
    segments, info = model.transcribe(
        str(audio_path),
        language="ru",
        beam_size=1,
        best_of=1,
        condition_on_previous_text=False,
        vad_filter=True,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return {"ok": True, "text": text, "language": info.language}


def execute(task: str, payload: dict[str, Any]) -> dict[str, Any]:
    if task == "ocr":
        return run_ocr(payload)
    if task == "transcribe":
        return run_transcription(payload)
    raise RuntimeError("Неизвестная задача модели.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("ocr", "transcribe"))
    parser.add_argument("payload")
    parser.add_argument("result")
    args = parser.parse_args(argv)
    result_path = Path(args.result)
    try:
        payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
        result = execute(args.task, payload)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0
