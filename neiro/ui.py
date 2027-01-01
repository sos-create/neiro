from __future__ import annotations

import os
import shutil
import traceback
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QThread, Signal, Qt, QPointF, QRectF
from PySide6.QtGui import (
    QFont, QFontDatabase, QFontMetrics, QPixmap, QImage, QPainter, QPainterPath, QPen, QColor,
)
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QSlider, QTextEdit, QVBoxLayout, QWidget, QLineEdit,
    QFrame, QSizePolicy, QSplitter,
)

from .image_tools import ImageEngine
from .paths import (
    APP_DIR, GENERATED_DIR, SOURCE_CACHE_DIR, ensure_data_dirs,
    set_data_dir, data_dir,
)
from .safety import disk_snapshot, DiskSpaceError


class Worker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, task):
        super().__init__()
        self.task = task

    def run(self):
        try:
            self.succeeded.emit(self.task(self.progress.emit))
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=3)}")


class MaskCanvas(QWidget):
    """Manual add/erase mask editor; no separate segmentation model is loaded."""

    def __init__(self, source: QImage, parent=None, initial_mask: QImage | None = None):
        super().__init__(parent)
        self.source = source.convertToFormat(QImage.Format.Format_RGB32)
        self.base_mask = QImage(self.source.size(), QImage.Format.Format_RGB32)
        self.base_mask.fill(QColor("black"))
        self.mask = self.base_mask.copy()
        self.brush_size = 30
        self.brush_add = True
        self.strokes: list[tuple[QPainterPath, int, bool]] = []
        self.current_path: QPainterPath | None = None
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)
        if initial_mask is not None and not initial_mask.isNull():
            self.base_mask = initial_mask.convertToFormat(QImage.Format.Format_RGB32).scaled(
                self.source.size(),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self.redraw_mask()

    def target_rect(self) -> QRectF:
        if self.source.isNull():
            return QRectF()
        scale = min(self.width() / self.source.width(), self.height() / self.source.height())
        width = self.source.width() * scale
        height = self.source.height() * scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def image_point(self, position: QPointF) -> QPointF | None:
        rect = self.target_rect()
        if not rect.contains(position):
            return None
        return QPointF(
            (position.x() - rect.x()) * self.source.width() / rect.width(),
            (position.y() - rect.y()) * self.source.height() / rect.height(),
        )

    def set_brush_size(self, value: int) -> None:
        self.brush_size = max(4, int(value))

    def set_brush_mode(self, add: bool) -> None:
        self.brush_add = bool(add)

    def clear_mask(self) -> None:
        self.base_mask.fill(QColor("black"))
        self.strokes.clear()
        self.current_path = None
        self.redraw_mask()

    def has_mask(self) -> bool:
        if self.strokes:
            return True
        image = self.base_mask.convertToFormat(QImage.Format.Format_Grayscale8)
        for y in range(image.height()):
            line = image.constScanLine(y)
            if any(line[x] > 8 for x in range(image.width())):
                return True
        return False

    def redraw_mask(self) -> None:
        self.mask = self.base_mask.copy()
        painter = QPainter(self.mask)
        for path, width, add in self.strokes:
            color = QColor("white") if add else QColor("black")
            painter.setPen(QPen(
                color, width, Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin,
            ))
            painter.drawPath(path)
        painter.end()
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#10141d"))
        rect = self.target_rect()
        if not rect.isEmpty():
            painter.drawImage(rect, self.source)
            painter.save()
            painter.setOpacity(0.30)
            painter.drawImage(rect, self.mask)
            painter.restore()
            painter.save()
            painter.translate(rect.topLeft())
            painter.scale(rect.width() / self.source.width(), rect.height() / self.source.height())
            for path, width, add in self.strokes:
                color = QColor(80, 190, 255, 230) if add else QColor(255, 90, 90, 230)
                painter.setPen(QPen(
                    color, width, Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin,
                ))
                painter.drawPath(path)
            painter.restore()
        painter.end()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.image_point(event.position())
        if point is None:
            return
        self.current_path = QPainterPath(point)
        self.strokes.append((self.current_path, self.brush_size, self.brush_add))
        self.redraw_mask()

    def mouseMoveEvent(self, event):
        if self.current_path is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        point = self.image_point(event.position())
        if point is None:
            return
        self.current_path.lineTo(point)
        self.redraw_mask()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.current_path = None


class MaskEditorDialog(QDialog):
    def __init__(self, source: QImage, parent=None, initial_mask: QImage | None = None):
        super().__init__(parent)
        self.setWindowTitle("Neiro — маска редактирования")
        self.resize(820, 680)
        self.mask_image: QImage | None = None
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Закрась голубым участок, который нужно изменить. Красная кисть стирает выделение. "
            "Всё вне маски будет сохранено из исходного изображения."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.canvas = MaskCanvas(source, self, initial_mask)
        layout.addWidget(self.canvas, 1)
        tools = QHBoxLayout()
        self.mode_button = QPushButton("Режим: добавить")
        self.mode_button.setCheckable(True)
        self.mode_button.toggled.connect(self._mode_changed)
        tools.addWidget(self.mode_button)
        tools.addWidget(QLabel("Размер кисти"))
        self.brush = QSlider(Qt.Orientation.Horizontal)
        self.brush.setRange(4, 120)
        self.brush.setValue(30)
        self.brush.valueChanged.connect(self.canvas.set_brush_size)
        tools.addWidget(self.brush, 1)
        clear = QPushButton("Очистить маску")
        clear.clicked.connect(self.canvas.clear_mask)
        tools.addWidget(clear)
        layout.addLayout(tools)
        buttons = QHBoxLayout()
        apply = QPushButton("Применить маску")
        apply.clicked.connect(self._accept_mask)
        cancel = QPushButton("Отмена")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(apply)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)

    def _mode_changed(self, erase: bool) -> None:
        self.canvas.set_brush_mode(not erase)
        self.mode_button.setText("Режим: стереть" if erase else "Режим: добавить")

    def _accept_mask(self) -> None:
        if not self.canvas.has_mask():
            QMessageBox.information(self, "Нет выделения", "Сначала закрась область, которую нужно изменить.")
            return
        self.mask_image = self.canvas.mask.copy()
        self.accept()


class ImageDialog(QDialog):
    """The generator is the application; there is no separate chat or translation window."""

    def __init__(self, parent=None, initial_image: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Neiro — Anima Turbo")
        screen = QApplication.primaryScreen()
        if screen:
            available = screen.availableGeometry()
            self.resize(min(1200, max(900, available.width() - 40)),
                        min(780, max(650, available.height() - 40)))
        else:
            self.resize(1200, 780)
        self.setMinimumSize(900, 650)
        self.engine = ImageEngine()
        self.source_image = initial_image
        self.mask_image_path: Path | None = None
        self.generated_path: Path | None = None
        self.worker: Worker | None = None
        self._registered_font_ids: list[int] = []
        self._cyrillic_font = self._find_cyrillic_font()
        QApplication.instance().setFont(QFont(self._cyrillic_font, 10))

        self.setStyleSheet("""
            QDialog, QWidget { background: #10141d; color: #e8edf7; font-family: "@FONT@"; }
            QLabel#muted { color: #9daabd; }
            QLabel#brand { color: #8db9ff; font-size: 24px; font-weight: 900; letter-spacing: 3px; }
            QLabel#status { color: #b7c8df; padding: 8px; background: #151d2b; border: 1px solid #2c3b52; border-radius: 9px; }
            QPushButton { background: #222d40; border: 1px solid #3a4b64; border-radius: 9px; padding: 9px 13px; color: #f3f6fb; }
            QPushButton:hover { background: #2d3e59; border-color: #6d91c4; }
            QPushButton:disabled { color: #6e7c91; background: #191f2a; border-color: #2a3444; }
            QPushButton#primary { background: #326bc2; border-color: #4a82d6; font-weight: 700; font-size: 15px; padding: 12px; }
            QPushButton#primary:hover { background: #3d7bd6; }
            QTextEdit, QLineEdit { background: #151d2a; border: 1px solid #2c3a50; border-radius: 9px; padding: 10px; selection-background-color: #396fc4; }
            QTextEdit:focus, QLineEdit:focus { border-color: #6597dc; }
            QLabel#preview { background: #121a27; border: 1px dashed #465a76; border-radius: 12px; }
            QFrame#panel { background: #151c29; border: 1px solid #273449; border-radius: 13px; }
            QSlider::groove:horizontal { height: 6px; background: #35445c; border-radius: 3px; }
            QSlider::handle:horizontal { background: #76a7ff; width: 15px; margin: -5px 0; border-radius: 7px; }
        """.replace("@FONT@", self._cyrillic_font))

        root = QVBoxLayout(self)
        header = QHBoxLayout()
        brand = QLabel("NEIRO")
        brand.setObjectName("brand")
        header.addWidget(brand)
        title = QLabel("Anima Turbo v1.2 · генератор аниме")
        title.setObjectName("muted")
        header.addWidget(title, 1)
        self.ram_label = QLabel("CPU · лимит процесса ≤ 6 ГБ · русский ввод")
        self.ram_label.setObjectName("muted")
        header.addWidget(self.ram_label)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        left_panel = QFrame()
        left_panel.setObjectName("panel")
        left = QVBoxLayout(left_panel)
        left.addWidget(QLabel("ОПИСАНИЕ ИЗОБРАЖЕНИЯ"))
        self.prompt = QTextEdit()
        self.prompt.setPlaceholderText(
            "Опиши по-русски персонажа, стиль, позу, одежду, фон и композицию…\n"
            "Например: взрослая аниме-девушка с длинными серебряными волосами, "
            "чёрный костюм, мягкий свет, детализированная иллюстрация."
        )
        self.prompt.setMinimumHeight(145)
        left.addWidget(self.prompt, 2)

        left.addWidget(QLabel("Исключить из изображения"))
        self.negative_prompt = QLineEdit()
        self.negative_prompt.setText(
            "worst quality, low quality, blurry, bad anatomy, bad hands, "
            "extra fingers, missing fingers, text, watermark, signature"
        )
        left.addWidget(self.negative_prompt)

        source_row = QHBoxLayout()
        self.source_button = QPushButton("Исходное изображение…")
        self.source_button.clicked.connect(self.choose_source)
        source_row.addWidget(self.source_button)
        self.clear_source_button = QPushButton("Без исходника")
        self.clear_source_button.clicked.connect(self.clear_source)
        source_row.addWidget(self.clear_source_button)
        left.addLayout(source_row)
        self.source_label = QLabel(self._source_label())
        self.source_label.setObjectName("muted")
        self.source_label.setWordWrap(True)
        left.addWidget(self.source_label)

        mask_row = QHBoxLayout()
        self.mask_button = QPushButton("Кисть / маска…")
        self.mask_button.clicked.connect(self.edit_mask)
        self.mask_button.setEnabled(bool(self.source_image))
        mask_row.addWidget(self.mask_button)
        self.mask_label = QLabel("Маска не задана")
        self.mask_label.setObjectName("muted")
        mask_row.addWidget(self.mask_label, 1)
        left.addLayout(mask_row)

        left.addWidget(QLabel("Сила редактирования"))
        strength_row = QHBoxLayout()
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(5, 100)
        self.strength.setValue(55)
        strength_row.addWidget(self.strength, 1)
        self.strength_label = QLabel("0.55")
        self.strength.valueChanged.connect(
            lambda value: self.strength_label.setText(f"{value / 100:.2f}")
        )
        strength_row.addWidget(self.strength_label)
        left.addLayout(strength_row)

        left.addWidget(QLabel("Скорость / качество"))
        step_row = QHBoxLayout()
        self.steps = QSlider(Qt.Orientation.Horizontal)
        self.steps.setRange(8, 12)
        self.steps.setValue(8)
        self.steps.valueChanged.connect(lambda value: self.steps_label.setText(f"{value} шагов"))
        step_row.addWidget(self.steps, 1)
        self.steps_label = QLabel("8 шагов")
        step_row.addWidget(self.steps_label)
        left.addLayout(step_row)

        left.addSpacing(6)
        self.generate_button = QPushButton("СОЗДАТЬ ИЗОБРАЖЕНИЕ")
        self.generate_button.setObjectName("primary")
        self.generate_button.clicked.connect(self.generate)
        left.addWidget(self.generate_button)

        self.save_button = QPushButton("Сохранить PNG…")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_image)
        left.addWidget(self.save_button)

        storage_row = QHBoxLayout()
        self.storage_button = QPushButton("Папка хранения…")
        self.storage_button.clicked.connect(self.choose_workspace)
        storage_row.addWidget(self.storage_button)
        self.cache_button = QPushButton("Очистить временный кэш")
        self.cache_button.clicked.connect(self.clear_temp_cache)
        storage_row.addWidget(self.cache_button)
        left.addLayout(storage_row)
        self.storage_label = QLabel(self._storage_description())
        self.storage_label.setObjectName("muted")
        self.storage_label.setWordWrap(True)
        left.addWidget(self.storage_label)
        splitter.addWidget(left_panel)

        right_panel = QFrame()
        right_panel.setObjectName("panel")
        right = QVBoxLayout(right_panel)
        preview_header = QHBoxLayout()
        preview_title = QLabel("ПРЕДПРОСМОТР")
        preview_title.setStyleSheet("font-weight: 700; letter-spacing: 1px;")
        preview_header.addWidget(preview_title)
        preview_header.addStretch(1)
        self.open_folder_button = QPushButton("Открыть папку результатов")
        self.open_folder_button.clicked.connect(self.open_output_folder)
        preview_header.addWidget(self.open_folder_button)
        right.addLayout(preview_header)
        self.preview = QLabel("Здесь появится результат генерации")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(400, 400)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        right.addWidget(self.preview, 1)
        self.status = QLabel(
            "Anima Turbo загружена в комплект установки. Запросы пишутся по-русски напрямую."
        )
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        splitter.addWidget(right_panel)
        splitter.setSizes([470, 700])

        if initial_image:
            self._show_source_preview(initial_image)

    def _font_has_cyrillic(self, family: str) -> bool:
        metrics = QFontMetrics(QFont(family, 10))
        return all(
            metrics.inFontUcs4(ord(character))
            for character in ("A", "a", "Я", "я", "Ё", "ё")
        )

    def _find_cyrillic_font(self) -> str:
        # Windows runners and some stripped-down installations may not register
        # their system fonts with Qt automatically. Load a known Windows font
        # explicitly before falling back to the fonts already registered.
        font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for filename in ("segoeui.ttf", "arial.ttf", "tahoma.ttf", "micross.ttf"):
            font_path = font_dir / filename
            if not font_path.is_file():
                continue
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            if font_id < 0:
                continue
            for family in QFontDatabase.applicationFontFamilies(font_id):
                if self._font_has_cyrillic(family):
                    self._registered_font_ids.append(font_id)
                    return family

        families = QFontDatabase.families()
        preferred = ("Segoe UI", "Arial", "Tahoma", "Microsoft Sans Serif")
        for name in preferred:
            for family in families:
                if family.casefold() == name.casefold() and self._font_has_cyrillic(family):
                    return family
        for family in families:
            if self._font_has_cyrillic(family):
                return family

        # Do not silently select an unverified arbitrary family. Windows 10/11
        # normally reaches the explicitly loaded Segoe UI fallback above.
        return QApplication.font().family() or "Segoe UI"

    def _source_label(self) -> str:
        return f"Исходник: {Path(self.source_image).name}" if self.source_image else "Исходное изображение не выбрано"

    def _storage_description(self) -> str:
        path = data_dir()
        try:
            free = disk_snapshot(path).free_gib
            return f"Результаты и временные файлы: {path}\nСвободно: {free:.1f} ГБ"
        except Exception:
            return f"Папка хранения: {path}\nСвободное место проверить не удалось"

    def choose_workspace(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Выбери папку хранения на диске с местом", str(data_dir())
        )
        if not selected:
            return
        try:
            target = set_data_dir(selected)
            self.storage_label.setText(self._storage_description())
            self.status.setText(f"Папка хранения изменена: {target}")
        except Exception as exc:
            self.status.setText(f"Не удалось сменить папку хранения: {exc}")

    def clear_temp_cache(self) -> None:
        # A selected mask lives in source-cache; clear the selection as well as the file.
        self._clear_mask()
        root = data_dir()
        removed = 0
        for path in (root / "cache", root / "source-cache"):
            if path.exists():
                for item in path.iterdir():
                    try:
                        if item.is_dir():
                            shutil.rmtree(item)
                        else:
                            item.unlink()
                        removed += 1
                    except OSError:
                        pass
        self.status.setText(
            f"Временный кэш очищен ({removed} объектов). Сохранённые изображения не затронуты."
        )
        self.storage_label.setText(self._storage_description())

    def open_output_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        ensure_data_dirs()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(GENERATED_DIR)))

    def _show_source_preview(self, path: str) -> None:
        self.source_image = path
        pixmap = QPixmap(path)
        if not pixmap.isNull():
            self.preview.setPixmap(pixmap.scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        self.source_label.setText(self._source_label())

    def choose_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Исходное изображение", str(Path.home()),
            "Изображения (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self._clear_mask()
            self._show_source_preview(path)
            self.mask_button.setEnabled(True)
            self.generate_button.setText("ИЗМЕНИТЬ ИЗОБРАЖЕНИЕ")

    def clear_source(self) -> None:
        self._clear_mask()
        self.source_image = None
        self.source_label.setText(self._source_label())
        self.mask_button.setEnabled(False)
        self.generate_button.setText("СОЗДАТЬ ИЗОБРАЖЕНИЕ")
        self.preview.clear()
        self.preview.setText("Здесь появится результат генерации")

    def _clear_mask(self) -> None:
        if self.mask_image_path:
            self.mask_image_path.unlink(missing_ok=True)
        self.mask_image_path = None
        self.mask_label.setText("Маска не задана")

    def edit_mask(self) -> None:
        if not self.source_image:
            self.status.setText("Сначала выбери исходное изображение.")
            return
        source = QImage(self.source_image)
        if source.isNull():
            self.status.setText("Не удалось открыть исходное изображение.")
            return
        initial = QImage(str(self.mask_image_path)) if self.mask_image_path else None
        editor = MaskEditorDialog(source, self, initial)
        if editor.exec() == QDialog.DialogCode.Accepted and editor.mask_image is not None:
            self._clear_mask()
            ensure_data_dirs()
            mask_path = SOURCE_CACHE_DIR / f"neiro-mask-{uuid4().hex}.png"
            if not editor.mask_image.save(str(mask_path), "PNG"):
                self.status.setText("Не удалось сохранить маску.")
                return
            self.mask_image_path = mask_path
            self.mask_label.setText("Маска готова")

    def generate(self) -> None:
        prompt = self.prompt.toPlainText().strip()
        if not prompt:
            self.status.setText("Введи описание изображения на русском или английском.")
            return
        self._set_busy(True)
        self.save_button.setEnabled(False)
        self.generated_path = None
        source = self.source_image
        mask = self.mask_image_path
        steps = self.steps.value()
        strength = self.strength.value() / 100
        negative = self.negative_prompt.text()

        def task(report):
            return self.engine.generate(
                prompt,
                source_image=source,
                mask_image=mask,
                strength=strength,
                steps=steps,
                negative_prompt=negative,
                progress=report,
            )

        self.worker = Worker(task)
        self.worker.progress.connect(self.status.setText)
        self.worker.succeeded.connect(self._generated)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _set_busy(self, busy: bool) -> None:
        for widget in (
            self.prompt, self.negative_prompt, self.source_button,
            self.clear_source_button, self.mask_button, self.strength,
            self.steps, self.generate_button, self.storage_button,
            self.cache_button, self.open_folder_button,
        ):
            widget.setEnabled(not busy)
        if not busy:
            self.mask_button.setEnabled(bool(self.source_image))

    def _generated(self, result) -> None:
        self._set_busy(False)
        self.generated_path = Path(result)
        pixmap = QPixmap(str(self.generated_path))
        if not pixmap.isNull():
            self.preview.setPixmap(pixmap.scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        self.status.setText(f"Готово: {self.generated_path}")
        self.save_button.setEnabled(True)
        self.storage_label.setText(self._storage_description())

    def _failed(self, error: str) -> None:
        self._set_busy(False)
        first_line = error.splitlines()[0] if error else "Неизвестная ошибка."
        low_space = (
            "No space left on device" in error
            or "[Errno 28]" in error
            or "WinError 112" in error
        )
        if low_space:
            first_line = (
                "На диске закончились свободные места. Готовые изображения не удалены. "
                "Нажми «Папка хранения…» и выбери другой диск."
            )
        elif "RAM" in error or "памяти 6 ГБ" in error:
            first_line = "Достигнут лимит памяти 6 ГБ. Закрой тяжёлые программы и повтори."
        self.status.setText(first_line)
        self.status.setToolTip(error)
        self.storage_label.setText(self._storage_description())

    def save_image(self) -> None:
        if not self.generated_path or not self.generated_path.is_file():
            return
        target, _ = QFileDialog.getSaveFileName(
            self, "Сохранить PNG", str(Path.home() / self.generated_path.name),
            "PNG (*.png)",
        )
        if target:
            destination = Path(target)
            if destination.suffix.lower() != ".png":
                destination = destination.with_suffix(".png")
            try:
                shutil.copy2(self.generated_path, destination)
                self.status.setText(f"Сохранено: {destination}")
            except OSError as exc:
                self.status.setText(f"Не удалось сохранить копию: {exc}")

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(
                self, "Генерация выполняется",
                "Дождись завершения текущей задачи перед закрытием программы.",
            )
            event.ignore()
            return
        event.accept()
