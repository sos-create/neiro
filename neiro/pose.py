from __future__ import annotations

import re

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QImage, QPainter, QPen, QColor


CONTROLNET_MODEL_NAME = "OpenPose ControlNet SD 1.5"
CONTROLNET_MODEL_URL = (
    "https://huggingface.co/webui/ControlNet-modules-safetensors/resolve/"
    "653355c3815dfe0a3749d591a62c06cc3407c079/"
    "control_openpose-fp16.safetensors"
)
CONTROLNET_MODEL_SHA256 = "337a30c5636697704370bd2413b43cebf1937abcdccc96f3525018ad5c220702"
CONTROLNET_MODEL_FILENAME = "control_openpose-fp16.safetensors"
POSE_MIN_FREE_RAM_GIB = 5.0

# COCO/OpenPose BODY_18 joints: nose, neck, shoulders, elbows, wrists,
# hips, knees, ankles, eyes and ears.
_POSE_POINTS = {
    "elegant_standing": [
        (0.51, 0.10), (0.51, 0.20), (0.42, 0.22), (0.34, 0.34), (0.37, 0.47),
        (0.60, 0.22), (0.68, 0.34), (0.62, 0.47), (0.45, 0.49), (0.43, 0.68),
        (0.40, 0.89), (0.56, 0.49), (0.59, 0.67), (0.63, 0.88),
        (0.495, 0.095), (0.525, 0.095), (0.48, 0.105), (0.55, 0.105),
    ],
    "sensual_standing": [
        (0.54, 0.10), (0.52, 0.20), (0.42, 0.22), (0.33, 0.34), (0.31, 0.47),
        (0.61, 0.22), (0.72, 0.34), (0.60, 0.49), (0.44, 0.49), (0.40, 0.67),
        (0.36, 0.88), (0.58, 0.49), (0.63, 0.67), (0.68, 0.85),
        (0.525, 0.095), (0.555, 0.095), (0.51, 0.105), (0.58, 0.105),
    ],
    "hand_on_hip": [
        (0.51, 0.10), (0.51, 0.20), (0.42, 0.22), (0.34, 0.34), (0.31, 0.47),
        (0.60, 0.22), (0.69, 0.34), (0.57, 0.48), (0.45, 0.49), (0.43, 0.68),
        (0.41, 0.88), (0.57, 0.49), (0.60, 0.68), (0.62, 0.88),
        (0.495, 0.095), (0.525, 0.095), (0.48, 0.105), (0.55, 0.105),
    ],
    "over_shoulder": [
        (0.47, 0.10), (0.51, 0.20), (0.41, 0.22), (0.33, 0.34), (0.37, 0.46),
        (0.61, 0.22), (0.69, 0.32), (0.62, 0.42), (0.46, 0.49), (0.42, 0.68),
        (0.37, 0.88), (0.57, 0.49), (0.64, 0.65), (0.70, 0.84),
        (0.455, 0.095), (0.485, 0.095), (0.44, 0.105), (0.51, 0.105),
    ],
    "sitting": [
        (0.51, 0.10), (0.51, 0.20), (0.42, 0.22), (0.34, 0.34), (0.36, 0.45),
        (0.60, 0.22), (0.69, 0.33), (0.63, 0.43), (0.45, 0.49), (0.57, 0.62),
        (0.81, 0.65), (0.56, 0.49), (0.45, 0.64), (0.30, 0.68),
        (0.495, 0.095), (0.525, 0.095), (0.48, 0.105), (0.55, 0.105),
    ],
    "kneeling": [
        (0.51, 0.10), (0.51, 0.20), (0.42, 0.22), (0.34, 0.34), (0.36, 0.46),
        (0.60, 0.22), (0.69, 0.34), (0.64, 0.46), (0.45, 0.49), (0.40, 0.67),
        (0.27, 0.82), (0.56, 0.49), (0.64, 0.67), (0.77, 0.82),
        (0.495, 0.095), (0.525, 0.095), (0.48, 0.105), (0.55, 0.105),
    ],
}


POSE_PRESETS = (
    ("elegant_standing", "Естественная элегантная стойка"),
    ("sensual_standing", "Плавная чувственная поза"),
    ("hand_on_hip", "Рука на талии"),
    ("over_shoulder", "Взгляд через плечо"),
    ("sitting", "Сидя"),
    ("kneeling", "На одном колене"),
)

_POSE_CHANGE_RE = re.compile(
    r"(поз[ауы]|поставь|поставить|измени поз|поменяй поз|"
    r"сделай.{0,30}(?:стойк|сидяч|поз)|"
    r"сидя|сидит|сесть|на колен|леж(?:а|ит|ать)|"
    r"через плечо|обернись|рук[ауи].{0,12}талии|"
    r"сексуальн|соблазнительн|чувственн|эротичн|"
    r"natural pose|change pose|sitting pose|kneeling pose)",
    re.IGNORECASE,
)


def is_pose_change_request(prompt: str) -> bool:
    return bool(_POSE_CHANGE_RE.search(prompt or ""))


def select_pose_preset(prompt: str, override: str = "auto") -> str | None:
    if override and override != "auto":
        return override if override in _POSE_POINTS else None
    text = (prompt or "").casefold().replace("ё", "е")
    if not is_pose_change_request(text):
        return None
    if re.search(r"сидя|сидит|сесть|на стул|на кресл", text):
        return "sitting"
    if re.search(r"на колен|коленях|kneeling", text):
        return "kneeling"
    if re.search(r"через плечо|обернись|оглядыва|over shoulder", text):
        return "over_shoulder"
    if re.search(r"рук[ауи].{0,12}талии|рук[ауи].{0,12}бедр", text):
        return "hand_on_hip"
    if re.search(r"сексуальн|соблазнительн|чувственн|эротичн", text):
        return "sensual_standing"
    return "elegant_standing"


def pose_prompt_tags(preset: str) -> str:
    guidance = {
        "elegant_standing": (
            "natural elegant full body pose, balanced weight distribution, relaxed shoulders, "
            "soft contrapposto, graceful hands, realistic body balance"
        ),
        "sensual_standing": (
            "adult, graceful sensual full body pose, subtle hip shift, gentle torso twist, "
            "relaxed shoulders, elegant hands, tasteful natural posture, balanced anatomy"
        ),
        "hand_on_hip": (
            "adult, elegant pose with one hand resting naturally on the hip, relaxed opposite arm, "
            "subtle weight shift, natural shoulders and hands"
        ),
        "over_shoulder": (
            "adult, graceful three-quarter body turn, looking back over one shoulder, "
            "natural neck and shoulder alignment, balanced stance"
        ),
        "sitting": (
            "adult, naturally seated pose, relaxed shoulders, stable seated balance, "
            "bent knees and anatomically plausible legs"
        ),
        "kneeling": (
            "adult, graceful kneeling pose, stable weight support, relaxed shoulders, "
            "natural arm placement and anatomically plausible legs"
        ),
    }
    return guidance.get(preset, guidance["elegant_standing"])


def render_openpose_map(preset: str, width: int = 512, height: int = 512) -> QImage:
    if preset not in _POSE_POINTS:
        raise ValueError(f"Неизвестный шаблон позы: {preset}")

    points = [QPointF(x * width, y * height) for x, y in _POSE_POINTS[preset]]
    connections = (
        (0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
        (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
        (0, 14), (14, 16), (0, 15), (15, 17), (8, 11),
    )
    palette = (
        "#ff0000", "#ff5500", "#ffaa00", "#ffff00", "#aaff00", "#55ff00",
        "#00ff00", "#00ff55", "#00ffaa", "#00ffff", "#00aaff", "#0055ff",
        "#0000ff", "#5500ff", "#aa00ff", "#ff00ff", "#ff00aa", "#ff0055",
    )

    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("black"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for index, (start, end) in enumerate(connections):
        pen = QPen(QColor(palette[index]), max(4, width // 72), Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawLine(points[start], points[end])
    joint_radius = max(4, width // 90)
    for index, point in enumerate(points):
        color = QColor(palette[index % len(palette)])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(point, joint_radius, joint_radius)
    painter.end()
    return image
