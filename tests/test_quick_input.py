import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from bdo_assistant.quick_input import QuickInputOverlay


def test_quick_input_emits_entered_text_and_closes() -> None:
    app = QApplication.instance() or QApplication([])
    widget = QuickInputOverlay()
    captured: list[str] = []
    widget.submitted.connect(captured.append)

    widget.show()
    widget.input.setText("Какой билд Ниндзя для PvE?")
    widget._submit()
    app.processEvents()

    assert captured == ["Какой билд Ниндзя для PvE?"]
    assert not widget.isVisible()
    widget.close()
