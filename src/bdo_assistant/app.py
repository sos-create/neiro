from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        from .worker import main as worker_main

        return worker_main(sys.argv[2:])

    if len(sys.argv) > 1 and sys.argv[1] == "--download-voice":
        from .models_setup import download_voice_tiny

        download_voice_tiny()
        return 0

    from PySide6.QtWidgets import QApplication

    from .ui import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("BDO Ninja Assistant")
    app.setOrganizationName("BDO Ninja Assistant")
    window = MainWindow()
    window.show()
    return app.exec()
