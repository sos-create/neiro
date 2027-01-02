from __future__ import annotations

import ctypes
import os
import sys

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QVBoxLayout, QWidget


class _CommandLineEdit(QLineEdit):
    escape_pressed = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.escape_pressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class QuickInputOverlay(QWidget):
    """Small topmost command bar; game remains visible while the user types."""

    submitted = Signal(str)

    def __init__(self) -> None:
        flags = (
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        super().__init__(None, flags)
        self.setWindowTitle("BDO Ninja Assistant — быстрый ввод")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, False)
        self.setWindowOpacity(0.97)
        self.setMinimumWidth(440)
        self.resize(720, 128)
        self._previous_foreground: int | None = None

        title = QLabel("ВОПРОС ПОМОЩНИКУ")
        title.setObjectName("quickTitle")
        self.hint = QLabel("Enter — отправить · Esc — закрыть · игра остаётся на экране")
        self.hint.setObjectName("quickHint")
        self.input = _CommandLineEdit()
        self.input.setObjectName("quickInputField")
        self.input.setPlaceholderText("Напиши вопрос или команду…")
        self.input.returnPressed.connect(self._submit)
        self.input.escape_pressed.connect(self.cancel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(7)
        layout.addWidget(title)
        layout.addWidget(self.input)
        footer = QHBoxLayout()
        footer.addWidget(self.hint)
        footer.addStretch(1)
        layout.addLayout(footer)

        self.setStyleSheet(
            """
            QWidget {
                background: rgba(15, 20, 29, 248);
                color: #edf3fb;
            }
            QLabel#quickTitle {
                color: #9dc3ed;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1px;
            }
            QLabel#quickHint {
                color: #9aa8bc;
                font-size: 10px;
            }
            QLineEdit#quickInputField {
                background: #222b3a;
                border: 1px solid #5b7898;
                border-radius: 7px;
                padding: 10px 12px;
                color: #f0f4fa;
                font-size: 14px;
                min-height: 24px;
            }
            """
        )
        self.hide()

    def _capture_previous_foreground(self) -> None:
        self._previous_foreground = None
        if sys.platform != "win32":
            return

        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return

        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        if process_id.value != os.getpid():
            self._previous_foreground = int(hwnd)

    def show_input(self, screen_index: int = 0) -> None:
        self._capture_previous_foreground()
        self.input.clear()
        screens = QGuiApplication.screens()
        if screens:
            index = min(max(screen_index, 0), len(screens) - 1)
            area = screens[index].availableGeometry()
            self.adjustSize()
            self.resize(min(780, max(440, area.width() - 80)), self.height())
            self.move(
                area.center().x() - self.width() // 2,
                area.bottom() - self.height() - 84,
            )
        self.show()
        self.raise_()
        self.activateWindow()
        self.input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.SetForegroundWindow.argtypes = [wintypes.HWND]
                user32.SetForegroundWindow.restype = wintypes.BOOL
                user32.SetForegroundWindow(wintypes.HWND(int(self.winId())))
            except (AttributeError, OSError, TypeError, ValueError):
                pass

    def _submit(self) -> None:
        value = self.input.text().strip()
        if not value:
            return
        self.hide()
        self.submitted.emit(value)
        self._restore_previous_foreground()

    def cancel(self) -> None:
        self.hide()
        self._restore_previous_foreground()

    def _restore_previous_foreground(self) -> None:
        hwnd = self._previous_foreground
        self._previous_foreground = None
        if hwnd is None or sys.platform != "win32":
            return

        def restore() -> None:
            try:
                import ctypes
                from ctypes import wintypes

                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.SetForegroundWindow.argtypes = [wintypes.HWND]
                user32.SetForegroundWindow.restype = wintypes.BOOL
                user32.SetForegroundWindow(wintypes.HWND(hwnd))
            except (AttributeError, OSError, TypeError, ValueError):
                pass

        QTimer.singleShot(80, restore)
