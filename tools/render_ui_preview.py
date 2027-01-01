from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QApplication
from neiro.ui import ImageDialog


def main() -> None:
    output = ROOT / "artifacts" / "ui"
    output.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication(["Neiro-Anima-Aesthetic-preview"])
    window = ImageDialog(None)
    window.setWindowTitle("Neiro — Anima Aesthetic 1.1 • генератор изображений")
    window.setWindowFlags(window.windowFlags() | Qt.WindowType.Window)
    window.resize(1180, 760)
    window.show()
    app.processEvents()
    metrics = QFontMetrics(window.prompt.font())
    missing = [
        character for character in "NEIRO AaЯяЁё"
        if not metrics.inFontUcs4(ord(character))
    ]
    if missing:
        raise RuntimeError(
            f"UI font {window._cyrillic_font!r} is missing glyphs: {missing}"
        )
    print(f"UI font selected: {window._cyrillic_font}; Latin and Cyrillic glyph checks passed.")
    if not window.grab().save(str(output / "neiro-main-window.png")):
        raise RuntimeError("Не удалось сохранить скриншот главного окна генератора.")
    print("Anima Aesthetic generator main window preview rendered.")
    window.close()
    app.processEvents()


if __name__ == "__main__":
    main()
