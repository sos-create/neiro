from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from .paths import model_dir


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


def extract_ocr_lines(
    boxes: Any,
    texts: Any,
    scores: Any,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Convert RapidOCR boxes into normalized, UI-friendly text locations."""
    if boxes is None or texts is None or scores is None:
        return []

    lines: list[dict[str, Any]] = []
    for points, raw_text, raw_score in zip(boxes, texts, scores):
        try:
            text = str(raw_text).strip()
            confidence = float(raw_score)
            point_list = list(points)
            if not text or not point_list:
                continue

            x = sum(float(point[0]) for point in point_list) / len(point_list)
            y = sum(float(point[1]) for point in point_list) / len(point_list)
        except (IndexError, TypeError, ValueError, ZeroDivisionError):
            continue

        normalized_x = max(0.0, min(1.0, x / max(width, 1)))
        normalized_y = max(0.0, min(1.0, y / max(height, 1)))
        lines.append(
            {
                "text": text,
                "confidence": round(confidence, 3),
                "x": round(normalized_x, 3),
                "y": round(normalized_y, 3),
                "region": _screen_region(normalized_x, normalized_y),
            }
        )
    return lines


def run_ocr(payload: dict[str, Any]) -> dict[str, Any]:
    image_path = Path(str(payload.get("image_path", "")))
    if not image_path.is_file():
        raise RuntimeError("Файл снимка не найден.")

    with Image.open(image_path) as image:
        width, height = image.size

    try:
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
    except ImportError as exc:
        raise RuntimeError(
            "Русский OCR не установлен. Выполни: pip install -e .[vision]"
        ) from exc

    # Russian/Cyrillic mobile recognition model. Disable the text-orientation
    # classifier for HUD screenshots and cap ONNX Runtime to a single thread.
    persistent_models = model_dir() / "rapidocr-cyrillic"
    persistent_models.mkdir(parents=True, exist_ok=True)
    engine = RapidOCR(
        params={
            "Global.model_root_dir": str(persistent_models),
            "Global.use_cls": False,
            "Global.text_score": 0.42,
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.lang_type": LangDet.MULTI,
            "Det.model_type": ModelType.MOBILE,
            "Det.ocr_version": OCRVersion.PPOCRV4,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": LangRec.CYRILLIC,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV4,
            "Rec.rec_batch_num": 2,
        }
    )
    output = engine(str(image_path))
    lines = extract_ocr_lines(
        getattr(output, "boxes", None),
        getattr(output, "txts", None),
        getattr(output, "scores", None),
        width,
        height,
    )
    return {
        "ok": True,
        "lines": lines,
        "text": "\n".join(line["text"] for line in lines),
        "image_size": [width, height],
        "language_model": "PP-OCRv4 Cyrillic mobile",
    }


def _find_whisper_cli() -> Path:
    override = os.environ.get("BDO_WHISPER_CLI")
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override))

    if getattr(sys, "frozen", False):
        candidates.append(Path(sys._MEIPASS) / "whisper-runtime" / "whisper-cli.exe")
    else:
        source_root = Path(__file__).resolve().parent
        candidates.extend(
            [
                source_root / "_runtime" / "whisper-cli.exe",
                source_root.parent.parent / "build" / "whisper-runtime" / "whisper-cli.exe",
            ]
        )

    located = shutil.which("whisper-cli")
    if located:
        candidates.append(Path(located))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "Не найден whisper-cli.exe. В готовой сборке он встроен; "
        "для запуска из исходников собери whisper.cpp и укажи BDO_WHISPER_CLI."
    )


def run_transcription(payload: dict[str, Any]) -> dict[str, Any]:
    audio_path = Path(str(payload.get("audio_path", "")))
    model_path = Path(str(payload.get("model_path", "")))
    if not audio_path.is_file():
        raise RuntimeError("Запись с микрофона не найдена.")
    if not model_path.is_file():
        raise RuntimeError("Локальная модель речи не установлена. Сначала скачай voice-tiny.")

    whisper_cli = _find_whisper_cli()
    prompt = (
        "Black Desert Online. Ниндзя, Наследие, Пробуждение, AP, DP, "
        "Кзарка, Кутум, Нару, Тувалла, Грифа, боссы, квесты, экипировка."
    )
    command = [
        str(whisper_cli),
        "--model",
        str(model_path),
        "--file",
        str(audio_path),
        "--language",
        "ru",
        "--threads",
        "1",
        "--processors",
        "1",
        "--best-of",
        "1",
        "--no-fallback",
        "--no-gpu",
        "--no-timestamps",
        "--no-prints",
        "--prompt",
        prompt,
    ]
    completed = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=150,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    )
    if completed.returncode != 0:
        details = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"whisper.cpp завершился с кодом {completed.returncode}: {details[-2000:]}"
        )

    transcript = completed.stdout.strip()
    return {"ok": True, "text": transcript, "language": "ru"}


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
