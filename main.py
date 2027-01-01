from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from bdo_companion.ui import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("BDO Ninja Companion")
    app.setOrganizationName("Open Companion")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
