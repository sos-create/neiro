from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import neiro.ui as ui


def main() -> None:
    output = Path("artifacts") / "ui"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neiro-ui-preview-") as temp:
        ui.DATA_DIR = Path(temp) / "data"
        ui.DATA_DIR.mkdir(parents=True, exist_ok=True)

        app = QApplication.instance() or QApplication(["Neiro-UI-preview"])
        main_window = ui.MainWindow()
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


if __name__ == "__main__":
    main()
