from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .capture import CaptureSettings, ScreenCaptureService


class _Signals(QObject):
    capture_error = Signal(str)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("BDO Ninja Companion")
        self.resize(1240, 780)
        self.setMinimumSize(900, 600)

        self._signals = _Signals(self)
        self._signals.capture_error.connect(self._show_capture_error)
        self._capture: ScreenCaptureService | None = None
        self._last_pixmap: QPixmap | None = None

        root = QWidget(self)
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        heading = QLabel("BDO NINJA COMPANION")
        heading.setObjectName("heading")
        subtitle = QLabel("Внешний помощник · без управления персонажем")
        subtitle.setObjectName("subtitle")
        layout.addWidget(heading)
        layout.addWidget(subtitle)

        controls = QHBoxLayout()
        self.backend = QComboBox()
        self.backend.addItem("Авто (DXcam → MSS)", "auto")
        self.backend.addItem("DXcam / DXGI", "dxcam")
        self.backend.addItem("MSS", "mss")
        self.monitor = QSpinBox()
        self.monitor.setRange(0, 15)
        self.monitor.setValue(0)
        self.monitor.setPrefix("Монитор ")
        self.fps_limit = QSpinBox()
        self.fps_limit.setRange(5, 60)
        self.fps_limit.setValue(30)
        self.fps_limit.setSuffix(" FPS")
        self.start_button = QPushButton("Начать захват")
        self.start_button.setObjectName("primary")
        self.stop_button = QPushButton("Остановить")
        self.stop_button.setEnabled(False)
        controls.addWidget(self.backend)
        controls.addWidget(self.monitor)
        controls.addWidget(self.fps_limit)
        controls.addStretch(1)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)

        content = QHBoxLayout()
        content.setSpacing(14)

        preview_panel = QFrame()
        preview_panel.setObjectName("panel")
        preview_layout = QVBoxLayout(preview_panel)
        preview_title_row = QHBoxLayout()
        preview_title = QLabel("ЗАХВАТ ЭКРАНА")
        preview_title.setObjectName("sectionTitle")
        self.fps_label = QLabel("0 FPS")
        self.fps_label.setObjectName("metric")
        preview_title_row.addWidget(preview_title)
        preview_title_row.addStretch(1)
        preview_title_row.addWidget(self.fps_label)
        preview_layout.addLayout(preview_title_row)

        self.preview = QLabel("Захват остановлен")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(600, 360)
        self.preview.setObjectName("preview")
        preview_layout.addWidget(self.preview, 1)
        self.capture_status = QLabel("Состояние: не запущен")
        self.capture_status.setObjectName("muted")
        preview_layout.addWidget(self.capture_status)
        content.addWidget(preview_panel, 7)

        side_panel = QFrame()
        side_panel.setObjectName("panel")
        side_panel.setMinimumWidth(270)
        side_layout = QVBoxLayout(side_panel)
        side_layout.setSpacing(10)

        ninja_title = QLabel("ПРОФИЛЬ ПЕРСОНАЖА")
        ninja_title.setObjectName("sectionTitle")
        side_layout.addWidget(ninja_title)
        class_value = QLabel("Класс: Ниндзя")
        class_value.setObjectName("value")
        side_layout.addWidget(class_value)

        spec_label = QLabel("Специализация")
        spec_label.setObjectName("muted")
        side_layout.addWidget(spec_label)
        self.specialization = QComboBox()
        self.specialization.addItems(
            ["Не выбрана", "Пробуждение", "Наследие"]
        )
        side_layout.addWidget(self.specialization)

        profile_note = QLabel(
            "Уровень, AP/DP, навыки и экипировка пока не считываются. "
            "Поля профиля и проверка данных будут добавлены следующим этапом."
        )
        profile_note.setWordWrap(True)
        profile_note.setObjectName("body")
        side_layout.addWidget(profile_note)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setObjectName("divider")
        side_layout.addWidget(divider)

        advice_title = QLabel("ПОДСКАЗКИ И ГАЙДЫ")
        advice_title.setObjectName("sectionTitle")
        side_layout.addWidget(advice_title)
        advice_note = QLabel(
            "Анализ экрана, база гайдов, планировщик прокачки и боевые "
            "рекомендации ещё не подключены. Здесь не отображаются "
            "вымышленные данные или фиктивные советы."
        )
        advice_note.setWordWrap(True)
        advice_note.setObjectName("body")
        side_layout.addWidget(advice_note)
        side_layout.addStretch(1)

        warning = QLabel(
            "Важно: разрешение Pearl Abyss на сторонний захват экрана "
            "не подтверждено. До письменного ответа поддержки не запускай "
            "это приложение вместе с BDO."
        )
        warning.setWordWrap(True)
        warning.setObjectName("warning")
        side_layout.addWidget(warning)
        content.addWidget(side_panel, 3)
        layout.addLayout(content, 1)

        self.start_button.clicked.connect(self._start_capture)
        self.stop_button.clicked.connect(self._stop_capture)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(33)
        self._refresh_timer.timeout.connect(self._refresh_preview)
        self._refresh_timer.start()

        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #10141c; color: #e8edf5; }
            QLabel#heading { font-size: 23px; font-weight: 700; letter-spacing: 2px; }
            QLabel#subtitle { color: #91a0b6; font-size: 12px; }
            QFrame#panel { background: #191f2b; border: 1px solid #293346; border-radius: 12px; }
            QLabel#sectionTitle { color: #9fb5d4; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
            QLabel#metric { color: #80d6ad; font-size: 15px; font-weight: 700; }
            QLabel#preview { background: #0b0e14; border: 1px solid #303a4d; border-radius: 8px; color: #8492a8; }
            QLabel#muted { color: #91a0b6; font-size: 11px; }
            QLabel#value { color: #f0f4fa; font-size: 15px; font-weight: 600; }
            QLabel#body { color: #bac5d5; font-size: 12px; }
            QLabel#warning { color: #f1c47b; background: #302719; border: 1px solid #604b2c; padding: 10px; border-radius: 8px; font-size: 11px; }
            QComboBox, QSpinBox { background: #222b3a; border: 1px solid #37465f; padding: 7px; border-radius: 6px; min-height: 20px; }
            QPushButton { background: #2a3445; border: 1px solid #3a4860; padding: 9px 14px; border-radius: 7px; }
            QPushButton:hover { background: #35435a; }
            QPushButton:disabled { color: #677387; background: #202734; }
            QPushButton#primary { background: #285d56; border-color: #347d70; font-weight: 600; }
            QPushButton#primary:hover { background: #327368; }
            QFrame#divider { color: #303b4e; }
            """
        )

    def _start_capture(self) -> None:
        if self._capture is not None and self._capture.is_running:
            return

        settings = CaptureSettings(
            fps=self.fps_limit.value(),
            monitor_index=self.monitor.value(),
            backend=str(self.backend.currentData()),
        )
        self._capture = ScreenCaptureService(
            settings=settings,
            on_error=self._signals.capture_error.emit,
        )
        self._capture.start()
        self.capture_status.setText("Состояние: запускается…")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    def _stop_capture(self) -> None:
        if self._capture is not None:
            self._capture.stop()
            self._capture = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.capture_status.setText("Состояние: остановлен")
        self.fps_label.setText("0 FPS")
        self._last_pixmap = None
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Захват остановлен")

    def _refresh_preview(self) -> None:
        if self._capture is None:
            return

        self.fps_label.setText(f"{self._capture.fps:.0f} FPS")
        backend = self._capture.backend_used
        if backend != "—":
            self.capture_status.setText(f"Состояние: захват активен · {backend}")

        frame = self._capture.latest_frame
        if frame is None:
            return

        height, width, _channels = frame.shape
        image = QImage(
            frame.data,
            width,
            height,
            frame.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self._last_pixmap = QPixmap.fromImage(image)
        self._scale_preview()

    def _scale_preview(self) -> None:
        if self._last_pixmap is None:
            return
        self.preview.setText("")
        self.preview.setPixmap(
            self._last_pixmap.scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _show_capture_error(self, message: str) -> None:
        self.capture_status.setText(f"Ошибка захвата: {message}")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt method name
        super().resizeEvent(event)
        self._scale_preview()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt method name
        self._refresh_timer.stop()
        self._stop_capture()
        event.accept()
