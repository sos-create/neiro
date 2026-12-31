from __future__ import annotations

import os
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import neiro.ui as ui
import neiro.engines as engines
import neiro.image_tools as image_tools


def main() -> None:
    output = Path("artifacts") / "ui"
    output.mkdir(parents=True, exist_ok=True)
    temp = tempfile.mkdtemp(prefix="neiro-ui-preview-")
    try:
        bundle = Path(__file__).resolve().parents[1] / "bundle"
        engines.BUNDLED_MODELS_DIR = bundle / "models"
        engines.BUNDLED_RUNTIME_DIR = bundle / "runtime"
        image_tools.BUNDLED_MODELS_DIR = bundle / "models"
        image_tools.BUNDLED_RUNTIME_DIR = bundle / "runtime"
        ui.DATA_DIR = Path(temp) / "data"
        ui.DATA_DIR.mkdir(parents=True, exist_ok=True)

        app = QApplication.instance() or QApplication(["Neiro-UI-preview"])
        main_window = ui.MainWindow()
        from PySide6.QtGui import QFontMetrics
        metrics = QFontMetrics(app.font())
        if not (metrics.inFontUcs4(ord("Я")) and metrics.inFontUcs4(ord("ё"))):
            raise RuntimeError(f"Selected font does not support Cyrillic: {main_window.ui_font_family}")
        print(f"UI font selected: {main_window.ui_font_family}")
        main_window.resize(1040, 700)
        main_window.show()
        app.processEvents()
        if not main_window.grab().save(str(output / "neiro-main-window.png")):
            raise RuntimeError("Could not save main window screenshot")

        dialog = ui.ImageDialog(main_window)
        dialog.resize(820, 650)
        dialog.show()
        app.processEvents()
        if not dialog.grab().save(str(output / "neiro-image-generator.png")):
            raise RuntimeError("Could not save image generator screenshot")

        dialog.close()
        main_window.close()
        app.processEvents()
    finally:
        # Windows may keep Qt/SQLite handles open until process shutdown.
        # The runner is disposable, so let its temp directory be reclaimed then.
        pass


if __name__ == "__main__":
    main()
