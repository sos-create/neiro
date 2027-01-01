from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from .engines import _download
from .paths import MODELS_DIR
from .safety import require_available_memory

Progress = Callable[[str], None]

# SCHP ATR-18, MIT-licensed human parsing, INT8 ONNX, about 69 MB.
# Classes: background, hat, hair, sunglasses, upper-clothes, skirt, pants,
# dress, belt, shoes, face, arms, legs, bag and scarf.
PARSER_MODEL_NAME = "SCHP ATR-18 INT8"
PARSER_MODEL_URL = (
    "https://huggingface.co/pirocheto/schp-atr-18/resolve/"
    "1ddc548f48cc1435a505e565ff5f56dcfe6017e3/"
    "onnx/schp-atr-18-int8-static.onnx"
)
PARSER_MODEL_SHA256 = "4420d8db8c1f266967c89485786b01209f6d405f320fc0f87e8ced49392cefb5"
PARSER_MODEL_FILENAME = "schp-atr-18-int8-static.onnx"
PARSER_INPUT_SIZE = 512

# Clothing and accessories. Face=11, hair=2, body parts=12..15, background=0.
CLOTHING_LABELS = frozenset({1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17})
# For pose edits, allow clothing, accessories and limbs to move, but keep face/hair
# from the source image outside the edit region to preserve visual identity.
POSE_EDIT_LABELS = frozenset(CLOTHING_LABELS | {12, 13, 14, 15})


def dilate_mask(mask, radius: int = 2):
    """Dependency-free binary dilation using NumPy."""
    import numpy as np

    result = (np.asarray(mask) > 0).astype(np.uint8)
    for _ in range(max(0, min(int(radius), 40))):
        padded = np.pad(result, 1, mode="constant")
        result = np.maximum.reduce(
            (
                padded[0:-2, 0:-2], padded[0:-2, 1:-1], padded[0:-2, 2:],
                padded[1:-1, 0:-2], padded[1:-1, 1:-1], padded[1:-1, 2:],
                padded[2:, 0:-2], padded[2:, 1:-1], padded[2:, 2:],
            )
        )
    return result


def clothing_labels_to_mask(label_map, dilation: int = 2, confidence=None, threshold: float = 0.42):
    """Select garment/accessory labels; optionally discard uncertain predictions."""
    import numpy as np

    labels = np.asarray(label_map)
    mask = np.isin(labels, tuple(CLOTHING_LABELS))
    if confidence is not None:
        mask &= np.asarray(confidence) >= float(threshold)
    return dilate_mask(mask, dilation)


def person_labels_to_edit_mask(label_map, padding_ratio: float = 0.06):
    """Mask garments and limbs for pose changes while retaining source face, hair and distant background."""
    import numpy as np

    labels = np.asarray(label_map)
    mask = np.isin(labels, tuple(POSE_EDIT_LABELS)).astype(np.uint8)
    if int(mask.sum()) < 20:
        raise ValueError("На изображении не удалось уверенно найти одежду и конечности персонажа.")
    # Expand around parsed garments/limbs, not a rectangular crop. The face and hair
    # classes remain excluded; far background pixels remain untouched.
    radius = max(6, min(32, int(min(labels.shape) * float(padding_ratio))))
    expanded = dilate_mask(mask, radius=radius)
    # Do not let the safety margin spill back over semantic face/hair classes.
    expanded[np.isin(labels, (2, 11))] = 0
    return expanded


def _mask_to_qimage(mask, target_size=None) -> QImage:
    import numpy as np

    values = (np.asarray(mask, dtype=np.uint8) * 255).copy()
    h, w = values.shape
    image = QImage(
        values.data, w, h, int(values.strides[0]), QImage.Format.Format_Grayscale8
    ).copy()
    if target_size is not None and image.size() != target_size:
        image = image.scaled(
            target_size,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
    return image.convertToFormat(QImage.Format.Format_RGB32)


class ClothingParser:
    """Lazy CPU-only person/clothing parser. Weights and ONNX Runtime are loaded on demand."""

    def __init__(self):
        self.model_path = MODELS_DIR / "vision" / PARSER_MODEL_FILENAME
        self._session = None

    def prepare(self, progress: Progress | None = None) -> Path:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.model_path.is_file():
            if progress:
                progress(f"Скачивание анализатора одежды {PARSER_MODEL_NAME} (~69 МБ)…")
            _download(PARSER_MODEL_URL, self.model_path, PARSER_MODEL_SHA256, progress)
        if not self.model_path.is_file():
            raise RuntimeError("Модель анализа одежды не скачалась.")
        return self.model_path

    def _get_session(self, progress: Progress | None = None):
        if self._session is not None:
            return self._session
        require_available_memory("анализ одежды и частей тела", 1.5)
        model_path = self.prepare(progress)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Не установлен ONNX Runtime. Переустанови Neiro, чтобы добавить анализатор одежды."
            ) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if progress:
            progress("Запускаю компактную нейросеть распознавания одежды…")
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        return self._session

    @staticmethod
    def _preprocess(source: QImage):
        import numpy as np

        if source.isNull():
            raise ValueError("Исходное изображение пустое.")
        sample = source.convertToFormat(QImage.Format.Format_RGB888).scaled(
            PARSER_INPUT_SIZE,
            PARSER_INPUT_SIZE,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        raw = np.frombuffer(sample.constBits(), dtype=np.uint8)
        rgb = raw[: PARSER_INPUT_SIZE * PARSER_INPUT_SIZE * 3].reshape(
            PARSER_INPUT_SIZE, PARSER_INPUT_SIZE, 3
        ).astype(np.float32) / 255.0
        # The published processor keeps RGB channel order and uses the
        # BGR-indexed training statistics without reversing the input channels.
        mean = np.asarray([0.406, 0.456, 0.485], dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray([0.225, 0.224, 0.229], dtype=np.float32).reshape(1, 1, 3)
        values = (rgb - mean) / std
        return np.transpose(values, (2, 0, 1))[None, ...].astype(np.float32)

    def label_map_with_confidence(self, source: QImage, progress: Progress | None = None):
        import numpy as np

        session = self._get_session(progress)
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError("В ONNX-модели сегментации отсутствуют входы или выходы.")
        input_name = inputs[0].name
        output_names = [output.name for output in outputs]
        output_name = (
            "parsing_logits"
            if "parsing_logits" in output_names
            else "logits" if "logits" in output_names
            else output_names[0]
        )
        if progress:
            progress("Анализирую одежду, волосы, лицо и фон…")
        values = np.asarray(
            session.run([output_name], {input_name: self._preprocess(source)})[0]
        )
        if values.ndim != 4 or values.shape[1] != 18:
            raise RuntimeError(f"Неожиданный формат карты сегментации: {values.shape}")
        labels = values.argmax(axis=1).squeeze().astype(np.uint8)
        # SCHP exports raw logits. Convert them to per-pixel class probabilities
        # before applying the confidence threshold to automatic clothing masks.
        shifted = values - values.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-8)
        confidence = probabilities.max(axis=1).squeeze().astype(np.float32)
        if labels.shape != (PARSER_INPUT_SIZE, PARSER_INPUT_SIZE):
            raise RuntimeError(f"Неожиданный размер карты сегментации: {labels.shape}")
        return labels, confidence

    def label_map(self, source: QImage, progress: Progress | None = None):
        labels, _confidence = self.label_map_with_confidence(source, progress)
        return labels

    def clothing_mask(self, source: QImage, progress: Progress | None = None) -> QImage:
        labels, confidence = self.label_map_with_confidence(source, progress)
        mask = clothing_labels_to_mask(labels, dilation=2, confidence=confidence, threshold=0.42)
        if int(mask.sum()) < 30:
            raise RuntimeError(
                "Нейросеть не смогла уверенно найти одежду. "
                "Это бывает на сильно стилизованных anime/furry-картинках. "
                "Открой кисть выделения и поправь область вручную."
            )
        if progress:
            progress("Одежда найдена. Лицо, волосы, кожа и фон исключены из маски; проверь красную область.")
        return _mask_to_qimage(mask, source.size())

    def person_edit_mask(self, source: QImage, progress: Progress | None = None) -> QImage:
        labels = self.label_map(source, progress)
        mask = person_labels_to_edit_mask(labels, padding_ratio=0.06)
        if progress:
            progress("Персонаж найден. Маска охватывает одежду и конечности, сохраняя исходные лицо и волосы.")
        return _mask_to_qimage(mask, source.size())
