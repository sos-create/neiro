from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


class GameOverlay(QWidget):
    """Visible, non-interactive topmost companion panel; it never injects into a game."""

    def __init__(self) -> None:
        flags = (
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        super().__init__(None, flags)
        self.setWindowTitle("BDO Ninja Assistant Overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setWindowOpacity(0.94)
        self.setFixedWidth(390)

        frame = QFrame(self)
        frame.setObjectName("overlayFrame")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(6)

        heading = QLabel("BDO NINJA ASSISTANT")
        heading.setObjectName("overlayHeading")
        self.message = QLabel("Панель поверх окон включена.")
        self.message.setObjectName("overlayMessage")
        self.message.setWordWrap(True)
        self.message.setMaximumHeight(210)
        layout.addWidget(heading)
        layout.addWidget(self.message)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(frame)

        self.setStyleSheet(
            """
            QWidget { background: transparent; color: #edf3fb; }
            QFrame#overlayFrame {
                background: rgba(15, 20, 29, 238);
                border: 1px solid #5b7898;
                border-radius: 10px;
            }
            QLabel#overlayHeading {
                color: #9dc3ed;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1px;
            }
            QLabel#overlayMessage {
                color: #f0f4fa;
                font-size: 12px;
            }
            """
        )
        self.hide()

    def show_message(self, text: str, screen_index: int = 0) -> None:
        self.message.setText((text.strip() or "Панель поверх окон включена.")[:1200])
        self.adjustSize()
        screens = QGuiApplication.screens()
        if screens:
            index = min(max(screen_index, 0), len(screens) - 1)
            area = screens[index].availableGeometry()
            self.move(area.right() - self.width() - 24, area.top() + 24)
        self.show()
        self.raise_()

    def hide_overlay(self) -> None:
        self.hide()
