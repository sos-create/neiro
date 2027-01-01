import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from neiro.ui import ImageDialog


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Neiro")
    app.setOrganizationName("Neiro")
    window = ImageDialog(None)
    window.setWindowTitle("Neiro — Anima Turbo • генератор изображений")
    window.setWindowFlags(window.windowFlags() | Qt.WindowType.Window)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
