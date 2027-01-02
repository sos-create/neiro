import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from bdo_assistant.overlay import GameOverlay


def test_overlay_is_topmost_non_activating_and_mouse_transparent() -> None:
    app = QApplication.instance() or QApplication([])
    overlay = GameOverlay()

    flags = overlay.windowFlags()
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert flags & Qt.WindowType.WindowTransparentForInput
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    overlay.show_message("AP 285 / DP 340")
    app.processEvents()
    assert overlay.isVisible()
    assert overlay.message.text() == "AP 285 / DP 340"
    overlay.close()
