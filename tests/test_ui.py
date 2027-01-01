import pytest
from PySide6.QtGui import QFontMetrics, QImage
from PySide6.QtWidgets import QApplication

import neiro.ui as ui


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication(["Neiro-UI-test"])
    yield app


def test_generator_is_the_main_window_and_understands_russian_prompt(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "data_dir", lambda: tmp_path)
    window = ui.ImageDialog()
    window.resize(1100, 740)
    window.show()
    qapp.processEvents()

    assert window.isVisible()
    assert window.prompt.isVisible()
    assert window.generate_button.isVisible()
    assert "Anima Aesthetic" in window.windowTitle()
    assert window.prompt.placeholderText().find("по-русски") >= 0
    assert not hasattr(window, "model_combo")
    assert not hasattr(window, "text_engine")
    assert not hasattr(window, "pose_combo")
    assert not hasattr(window, "prepare_button")
    assert "6 ГБ" in window.ram_label.text()
    assert "лимит процесса" in window.ram_label.text()
    assert window.steps.value() == 20
    assert window.steps.maximum() == 30
    assert not hasattr(window, "negative_prompt")

    assert window._cyrillic_font
    metrics = QFontMetrics(window.prompt.font())
    for character in "AaЯяЁё":
        assert metrics.inFontUcs4(ord(character)), (
            f"Selected UI font {window._cyrillic_font!r} cannot render {character!r}"
        )
    assert "по-русски" in window.prompt.placeholderText()
    window.close()
    qapp.processEvents()


def test_ui_disables_generation_controls_while_running(qapp):
    window = ui.ImageDialog()
    window._set_busy(True)
    assert not window.generate_button.isEnabled()
    assert not window.prompt.isEnabled()
    assert not window.steps.isEnabled()
    window._set_busy(False)
    assert window.generate_button.isEnabled()
    assert window.prompt.isEnabled()
    window.close()


def test_mask_canvas_draws_and_clears_a_mask(qapp):
    from PySide6.QtGui import QPainterPath
    from PySide6.QtCore import QPointF
    image = QImage(320, 240, QImage.Format.Format_RGB32)
    image.fill(0xFFFFFFFF)
    canvas = ui.MaskCanvas(image)
    assert not canvas.has_mask()
    path = QPainterPath(QPointF(40, 40))
    path.lineTo(QPointF(120, 120))
    canvas.strokes.append((path, 24, True))
    canvas.redraw_mask()
    assert canvas.has_mask()
    canvas.clear_mask()
    assert not canvas.has_mask()


def test_manual_mask_editor_has_no_second_neural_network(qapp):
    image = QImage(512, 512, QImage.Format.Format_RGB32)
    image.fill(0xFFFFFFFF)
    dialog = ui.MaskEditorDialog(image)
    assert hasattr(dialog, "canvas")
    assert not hasattr(dialog, "auto_button")
    dialog.close()
