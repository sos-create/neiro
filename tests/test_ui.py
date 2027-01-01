import pytest
from PySide6.QtGui import QFontDatabase, QFontMetrics
from PySide6.QtWidgets import QApplication

import neiro.ui as ui


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication(["Neiro-UI-test"])
    yield app


def test_main_window_renders_complete_chat_layout(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "DATA_DIR", tmp_path)
    window = ui.MainWindow()
    window.resize(1040, 700)
    window.show()
    qapp.processEvents()

    for widget_name in (
        "new_chat_button", "chat_list", "model_status", "model_button",
        "image_button", "chat_view", "input", "attach_button",
        "download_image_button", "send_button", "status_label",
    ):
        widget = getattr(window, widget_name)
        assert widget.isVisible(), f"{widget_name} is not visible"

    assert window.minimumWidth() <= window.width()
    assert window.minimumHeight() <= window.height()
    cyrillic = set(QFontDatabase.families(QFontDatabase.WritingSystem.Cyrillic))
    assert window.ui_font_family in cyrillic
    metrics = QFontMetrics(qapp.font())
    assert metrics.inFontUcs4(ord("Я")) and metrics.inFontUcs4(ord("ё"))
    assert "#10141d" in window.styleSheet()
    assert "modeBadge" in window.styleSheet()
    window.close()
    qapp.processEvents()


def test_image_dialog_renders_controls_and_safe_mode(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "DATA_DIR", tmp_path)
    parent = ui.QMainWindow()
    parent.llm = None
    dialog = ui.ImageDialog(parent)
    dialog.resize(820, 650)
    dialog.show()
    qapp.processEvents()

    for widget_name in (
        "model_status", "model_combo", "prepare_button", "prompt", "negative_prompt",
        "source_button", "clear_source_button", "mask_button", "mask_label", "pose_combo", "strength",
        "preview", "status", "generate_button", "save_button",
    ):
        assert getattr(dialog, widget_name).isVisible(), f"{widget_name} is not visible"

    labels = [label.text() for label in dialog.findChildren(ui.QLabel)]
    assert any("512×512" in label and "RAM" in label for label in labels)
    assert not hasattr(dialog, "custom_button")
    assert "AbyssOrangeMix3 A1" in dialog.model_status.text()
    assert dialog.model_combo.currentData() == "aom3a1"
    assert dialog.pose_combo.currentData() == "auto"
    assert not dialog.mask_button.isEnabled()
    assert not dialog.save_button.isEnabled()
    dialog.close()
    parent.close()
    qapp.processEvents()


def test_mask_canvas_tracks_brush_strokes_and_can_clear(qapp):
    from PySide6.QtGui import QImage, QColor, QPainterPath
    from PySide6.QtCore import QPointF
    canvas_image = QImage(320, 240, QImage.Format.Format_RGB32)
    canvas_image.fill(QColor("white"))
    canvas = ui.MaskCanvas(canvas_image)
    assert not canvas.has_mask()
    path = QPainterPath(QPointF(40, 40))
    path.lineTo(QPointF(120, 120))
    canvas.strokes.append((path, 24, True))
    canvas.redraw_mask()
    assert canvas.has_mask()
    canvas.clear_mask()
    assert not canvas.has_mask()


def test_busy_state_disables_image_actions_and_restores_them(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "DATA_DIR", tmp_path)
    dialog = ui.ImageDialog()
    dialog._set_busy(True)
    assert not dialog.generate_button.isEnabled()
    assert not dialog.prompt.isEnabled()
    assert not dialog.model_combo.isEnabled()
    assert not dialog.pose_combo.isEnabled()
    dialog._set_busy(False)
    assert dialog.generate_button.isEnabled()
    assert dialog.prompt.isEnabled()
    assert dialog.pose_combo.isEnabled()
    dialog.close()
