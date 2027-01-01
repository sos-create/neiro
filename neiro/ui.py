from __future__ import annotations

import html
import os
import re
import shutil
import sys
import traceback
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QThread, Signal, Qt, QUrl, QPointF, QRectF
from PySide6.QtGui import (
    QDesktopServices, QFont, QFontDatabase, QPixmap, QImage,
    QPainter, QPainterPath, QPen, QColor,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFileDialog, QInputDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QTextBrowser, QTextEdit, QVBoxLayout, QWidget,
    QSplitter, QFrame, QLineEdit, QComboBox,
)

from .engines import LocalLLM
from .attachments import download_image_from_url
from .image_tools import (
    ImageEngine,
    IMAGE_PROMPT_TRANSLATION_SYSTEM_PROMPT,
    preserve_russian_image_intent,
)
from .paths import ATTACHMENTS_DIR, DATA_DIR, GENERATED_DIR
from .storage import ChatStore
from .web_search import search_web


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
    """Paint white edit regions over a source image while keeping a same-size binary mask."""

    def __init__(self, source: QImage, parent=None):
        super().__init__(parent)
        self.source = source.convertToFormat(QImage.Format.Format_RGB32)
        self.mask = QImage(self.source.size(), QImage.Format.Format_RGB32)
        self.mask.fill(QColor("black"))
        self.brush_size = 32
        self.strokes: list[tuple[QPainterPath, int]] = []
        self.current_path: QPainterPath | None = None
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)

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

    def clear_mask(self) -> None:
        self.strokes.clear()
        self.current_path = None
        self.mask.fill(QColor("black"))
        self.update()

    def has_mask(self) -> bool:
        return bool(self.strokes)

    def redraw_mask(self) -> None:
        self.mask.fill(QColor("black"))
        painter = QPainter(self.mask)
        for path, width in self.strokes:
            pen = QPen(QColor("white"), width, Qt.PenStyle.SolidLine,
                       Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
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
            painter.translate(rect.topLeft())
            painter.scale(rect.width() / self.source.width(), rect.height() / self.source.height())
            for path, width in self.strokes:
                pen = QPen(QColor(255, 65, 85, 165), width, Qt.PenStyle.SolidLine,
                           Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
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
        self.strokes.append((self.current_path, self.brush_size))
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
    def __init__(self, source: QImage, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Neiro — выделение области изменения")
        self.resize(760, 620)
        self.mask_image: QImage | None = None

        layout = QVBoxLayout(self)
        hint = QLabel(
            "Закрась красным только те участки, которые нужно изменить. "
            "Для сохранения персонажа не закрашивай лицо, волосы и фон. "
            "Всё, что осталось без маски, будет сохранено из исходника."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.canvas = MaskCanvas(source, self)
        layout.addWidget(self.canvas, 1)

        brush_row = QHBoxLayout()
        brush_row.addWidget(QLabel("Размер кисти"))
        self.brush = QSlider(Qt.Orientation.Horizontal)
        self.brush.setRange(4, 100)
        self.brush.setValue(32)
        self.brush.valueChanged.connect(self.canvas.set_brush_size)
        brush_row.addWidget(self.brush, 1)
        self.clear_button = QPushButton("Очистить выделение")
        self.clear_button.clicked.connect(self.canvas.clear_mask)
        brush_row.addWidget(self.clear_button)
        layout.addLayout(brush_row)

        buttons = QHBoxLayout()
        self.apply_button = QPushButton("Применить маску")
        self.apply_button.clicked.connect(self.apply_mask)
        buttons.addWidget(self.apply_button)
        cancel_button = QPushButton("Отмена")
        cancel_button.clicked.connect(self.reject)
        buttons.addWidget(cancel_button)
        layout.addLayout(buttons)

    def apply_mask(self):
        if not self.canvas.has_mask():
            QMessageBox.information(self, "Нет выделения", "Сначала закрась область, которую нужно изменить.")
            return
        self.mask_image = self.canvas.mask.convertToFormat(QImage.Format.Format_Grayscale8)
        self.accept()


class ImageDialog(QDialog):
    def __init__(self, parent=None, initial_image: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Neiro — генерация и редактирование")
        self.resize(820, 650)
        self.setMinimumSize(680, 520)
        screen = QApplication.primaryScreen()
        if screen:
            available = screen.availableGeometry()
            self.resize(min(820, max(680, available.width() - 60)),
                        min(650, max(520, available.height() - 70)))
        self.engine = ImageEngine()
        self.text_engine = getattr(parent, "llm", None)
        self.source_image = initial_image
        self.mask_image_path: Path | None = None
        self.generated_path: Path | None = None
        self.worker: Worker | None = None

        root = QVBoxLayout(self)
        intro = QLabel(
            "Две локальные SD 1.5 модели: Hassaku v1.2 и AbyssOrangeMix3 A1. "
            "AOM3A1 — аниме-модель с поддержкой NSFW; Qwen3 переводит русские запросы в Danbooru-теги. "
            "До 512×512 и 25 шагов на CPU; перед запуском проверяется RAM."
        )
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        root.addWidget(intro)

        self.model_status = QLabel(self._model_state())
        self.model_status.setObjectName("muted")
        root.addWidget(self.model_status)

        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItem("Hassaku v1.2 — anime", "hassaku")
        self.model_combo.addItem("AbyssOrangeMix3 A1 — anime / NSFW", "aom3a1")
        self.model_combo.setCurrentIndex(1)
        self.engine.select_model(self.model_combo.currentData())
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        model_row.addWidget(self.model_combo, 1)
        self.prepare_button = QPushButton("Скачать выбранную модель")
        self.prepare_button.clicked.connect(self.prepare_generator)
        model_row.addWidget(self.prepare_button)
        root.addLayout(model_row)
        self._refresh_model_controls()

        self.prompt = QTextEdit()
        self.prompt.setPlaceholderText("Опиши, что нужно создать или как изменить исходное изображение…")
        self.prompt.setFixedHeight(90)
        root.addWidget(self.prompt)
        self.negative_prompt = QLineEdit()
        self.negative_prompt.setText(
            "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, "
            "missing fingers, malformed limbs, duplicate, text, watermark, signature"
        )
        self.negative_prompt.setPlaceholderText("Что исключить из изображения (negative prompt)…")
        root.addWidget(self.negative_prompt)

        source_row = QHBoxLayout()
        self.source_label = QLabel(self._source_label())
        self.source_label.setObjectName("muted")
        source_row.addWidget(self.source_label, 1)
        self.source_button = QPushButton("Выбрать исходное изображение")
        self.source_button.clicked.connect(self.choose_source)
        source_row.addWidget(self.source_button)
        self.clear_source_button = QPushButton("Без исходника")
        self.clear_source_button.clicked.connect(self.clear_source)
        source_row.addWidget(self.clear_source_button)
        root.addLayout(source_row)

        mask_row = QHBoxLayout()
        self.mask_label = QLabel("Маска не задана — можно отметить область кистью.")
        self.mask_label.setObjectName("muted")
        mask_row.addWidget(self.mask_label, 1)
        self.mask_button = QPushButton("Выделить область кистью")
        self.mask_button.clicked.connect(self.edit_mask)
        self.mask_button.setEnabled(bool(self.source_image))
        mask_row.addWidget(self.mask_button)
        root.addLayout(mask_row)

        options = QHBoxLayout()
        options.addWidget(QLabel("Сила изменения"))
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(5, 100)
        self.strength.setValue(45)
        options.addWidget(self.strength, 1)
        self.strength_label = QLabel("0.45")
        self.strength.valueChanged.connect(lambda value: self.strength_label.setText(f"{value / 100:.2f}"))
        options.addWidget(self.strength_label)
        options.addWidget(QLabel("Качество: 25 шагов"))
        root.addLayout(options)

        self.preview = QLabel("Здесь появится результат")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(220)
        self.preview.setObjectName("preview")
        root.addWidget(self.preview, 1)

        self.status = QLabel(
            f"{self.engine.model_name} и CPU-движок уже установлены."
            if self.engine._model_is_ready() and self.engine._find_cli()
            else f"Для генерации подготовь выбранную модель {self.engine.model_name}."
        )
        self.status.setWordWrap(True)
        self.status.setObjectName("muted")
        root.addWidget(self.status)

        buttons = QHBoxLayout()
        self.generate_button = QPushButton("Создать изображение" if not self.source_image else "Изменить изображение")
        self.generate_button.clicked.connect(self.generate)
        buttons.addWidget(self.generate_button)
        self.save_button = QPushButton("Сохранить PNG…")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_image)
        buttons.addWidget(self.save_button)
        close_button = QPushButton("Закрыть")
        close_button.clicked.connect(self.close)
        buttons.addWidget(close_button)
        root.addLayout(buttons)

    def _model_state(self) -> str:
        info = self.engine.model_info
        if self.engine._model_is_ready():
            return f"{info['name']} установлена — готова к локальной генерации."
        return f"{info['name']} ещё не загружена ({info['size']}); загрузка проверяется по SHA256."

    def _refresh_model_controls(self) -> None:
        info = self.engine.model_info
        self.model_status.setText(self._model_state())
        if self.engine._model_is_ready() and self.engine._find_cli():
            self.prepare_button.setText(f"{info['name']} установлена")
            self.prepare_button.setEnabled(False)
        elif self.engine._model_is_ready():
            self.prepare_button.setText("Подготовить CPU-движок")
            self.prepare_button.setEnabled(True)
        else:
            self.prepare_button.setText(f"Скачать {info['name']} ({info['size']})")
            self.prepare_button.setEnabled(True)

    def _model_changed(self, index: int) -> None:
        self.engine.select_model(self.model_combo.itemData(index))
        self._refresh_model_controls()

    def _source_label(self) -> str:
        return f"Исходник: {Path(self.source_image).name}" if self.source_image else "Исходное изображение не выбрано"

    def _clear_mask(self) -> None:
        if self.mask_image_path:
            self.mask_image_path.unlink(missing_ok=True)
        self.mask_image_path = None
        self.mask_label.setText("Маска не задана — можно отметить область кистью.")

    def edit_mask(self):
        if not self.source_image:
            QMessageBox.information(self, "Нет исходника", "Сначала выбери исходное изображение.")
            return
        source = QImage(str(self.source_image))
        if source.isNull():
            QMessageBox.critical(self, "Ошибка", "Не удалось открыть исходное изображение.")
            return
        editor = MaskEditorDialog(source, self)
        if editor.exec() == QDialog.DialogCode.Accepted and editor.mask_image is not None:
            self._clear_mask()
            mask_dir = DATA_DIR / "source-cache"
            mask_dir.mkdir(parents=True, exist_ok=True)
            mask_path = mask_dir / f"neiro-user-mask-{uuid4().hex}.png"
            if not editor.mask_image.save(str(mask_path), "PNG"):
                QMessageBox.critical(self, "Ошибка", "Не удалось сохранить маску.")
                return
            self.mask_image_path = mask_path
            self.mask_label.setText("Маска готова: будут изменены только выделенные участки.")

    def choose_source(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Исходное изображение", str(Path.home()),
            "Изображения (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self._clear_mask()
            self.source_image = path
            self.source_label.setText(self._source_label())
            self.mask_button.setEnabled(True)
            self.generate_button.setText("Изменить изображение")

    def clear_source(self):
        self._clear_mask()
        self.source_image = None
        self.source_label.setText(self._source_label())
        self.mask_button.setEnabled(False)
        self.generate_button.setText("Создать изображение")

    def prepare_generator(self):
        answer = QMessageBox.question(
            self, "Скачать модель изображений?",
            f"Будут подготовлены CPU-движок и выбранная модель {self.engine.model_name} ({self.engine.model_info['size']}). "
            "Генерация выполняется локально на CPU; на N150 один результат может занимать 10–15 минут или дольше. Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._set_busy(True)
        def task(report):
            if self.text_engine:
                report("Освобождаю RAM: останавливаю текстовую модель…")
                self.text_engine.stop()
            return self.engine.prepare(report)
        self.worker = Worker(task)
        self.worker.progress.connect(self.status.setText)
        self.worker.succeeded.connect(self._prepared)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _prepared(self, _result):
        self._set_busy(False)
        self._refresh_model_controls()
        self.status.setText(f"{self.engine.model_name} подготовлена. Теперь можно работать офлайн.")

    def _failed(self, error: str):
        self._set_busy(False)
        self.status.setText(error.splitlines()[0])
        QMessageBox.critical(self, "Ошибка", error[:2500])

    def generate(self):
        if not self.prompt.toPlainText().strip():
            QMessageBox.information(self, "Нет описания", "Напиши, что нужно создать или изменить.")
            return
        prompt = self.prompt.toPlainText().strip()
        source_image = self.source_image
        strength = self.strength.value() / 100
        major_edit = bool(source_image and re.search(
            r"(раздень\w*|раздеть|раздет\w*|обнаж\w*|"
            r"(?:убери|убрать|уберите|сними|снять|снимите)\s+(?:всю\s+)?"
            r"(?:одежд\w*|плать\w*|куртк\w*|рубашк\w*|брюк\w*)|"
            r"без\s+одежд\w*|nude|naked|undress|remove\s+(the\s+)?clothes?)",
            prompt,
            flags=re.IGNORECASE,
        ))
        mask_image = self.mask_image_path
        if major_edit and not mask_image:
            QMessageBox.information(
                self, "Нужно выделить одежду",
                "Чтобы не менять лицо и внешность персонажа, сначала закрась кистью только одежду. "
                "Не выделяй лицо, волосы и фон.",
            )
            self.edit_mask()
            mask_image = self.mask_image_path
            if not mask_image:
                return
        if major_edit and mask_image:
            strength = max(strength, 0.78)
        self._set_busy(True)
        self.save_button.setEnabled(False)

        negative_prompt = self.negative_prompt.text()

        def task(report):
            generation_prompt = prompt
            has_cyrillic = any("\u0400" <= char <= "\u04ff" for char in prompt)
            if major_edit and mask_image:
                report("Изменяется только нарисованная область одежды; лицо и остальная часть исходника сохраняются.")
            if has_cyrillic:
                if not self.text_engine:
                    raise RuntimeError("Для русскоязычных запросов нужен локальный переводчик Qwen3.")
                report("Qwen3 переводит русский запрос в английские Danbooru-теги…")
                try:
                    translated = self.text_engine.chat(
                        [
                            {"role": "system", "content": IMAGE_PROMPT_TRANSLATION_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        report,
                    ).strip()
                    if not translated:
                        raise RuntimeError("Qwen3 вернула пустой перевод.")
                    generation_prompt = preserve_russian_image_intent(prompt, translated)
                    report(f"Промпт подготовлен: {generation_prompt[:220]}")
                    report("Перевод готов; освобождаю RAM перед запуском генератора…")
                finally:
                    self.text_engine.stop()
            elif self.text_engine:
                report("Освобождаю RAM: останавливаю текстовую модель…")
                self.text_engine.stop()

            if self.engine._find_cli() is None:
                self.engine.download_runtime(report)
            if not self.engine._model_is_ready():
                self.engine.download_model(report)
            return self.engine.generate(
                generation_prompt,
                source_image=source_image,
                mask_image=mask_image,
                strength=strength,
                steps=25,
                negative_prompt=negative_prompt,
                progress=report,
            )

        self.worker = Worker(task)
        self.worker.progress.connect(self.status.setText)
        self.worker.succeeded.connect(self._generated)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _generated(self, result):
        self.generated_path = Path(result)
        pixmap = QPixmap(str(self.generated_path))
        if not pixmap.isNull():
            self.preview.setPixmap(
                pixmap.scaled(
                    self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        self.status.setText(f"Готово: {self.generated_path}")
        self._set_busy(False)
        self.save_button.setEnabled(True)

    def _set_busy(self, busy: bool):
        for widget in (
            self.prepare_button, self.model_combo, self.prompt, self.negative_prompt,
            self.source_button, self.clear_source_button, self.mask_button,
            self.strength, self.generate_button,
        ):
            widget.setEnabled(not busy)
        if not busy:
            self._refresh_model_controls()

    def save_image(self):
        if not self.generated_path or not self.generated_path.exists():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить изображение", str(Path.home() / self.generated_path.name),
            "PNG (*.png)",
        )
        if path:
            target = Path(path)
            if target.suffix.lower() != ".png":
                target = target.with_suffix(".png")
            shutil.copy2(self.generated_path, target)
            self.status.setText(f"Сохранено: {target}")

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(
                self, "Операция выполняется",
                "Дождись окончания загрузки или генерации перед закрытием этого окна.",
            )
            event.ignore()
            return
        event.accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Neiro — локальный ИИ")
        self.resize(1040, 700)
        self.setMinimumSize(760, 520)
        screen = QApplication.primaryScreen()
        if screen:
            available = screen.availableGeometry()
            self.resize(min(1120, max(760, available.width() - 60)),
                        min(760, max(520, available.height() - 60)))

        self.store = ChatStore(DATA_DIR / "neiro.sqlite3")
        self.current_chat_id = self.store.ensure_chat()
        self.llm = LocalLLM()
        self.worker: Worker | None = None
        self.pending_attachments: list[str] = []

        # Pick an installed font with explicit Cyrillic coverage.
        cyrillic_families = {
            family.casefold(): family
            for family in QFontDatabase.families(QFontDatabase.WritingSystem.Cyrillic)
        }
        # The Windows offscreen Qt plugin may not enumerate installed system
        # fonts. Register the OS-provided fonts directly; no font is downloaded
        # or copied into the installer.
        if not cyrillic_families and os.name == "nt":
            windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
            for filename in ("segoeui.ttf", "arial.ttf", "tahoma.ttf", "micross.ttf"):
                font_path = windows_fonts / filename
                if font_path.is_file():
                    font_id = QFontDatabase.addApplicationFont(str(font_path))
                    if font_id >= 0:
                        for family in QFontDatabase.applicationFontFamilies(font_id):
                            cyrillic_families[family.casefold()] = family
                        if cyrillic_families:
                            break
        self.ui_font_family = next(
            (
                cyrillic_families[name.casefold()]
                for name in ("Segoe UI", "Arial", "Tahoma", "Microsoft Sans Serif", "DejaVu Sans", "Liberation Sans")
                if name.casefold() in cyrillic_families
            ),
            next(iter(cyrillic_families.values()), "Segoe UI"),
        )
        app = QApplication.instance()
        if app:
            app.setFont(QFont(self.ui_font_family, 10))

        self._build_ui()
        self._refresh_chats(self.current_chat_id)
        self._render_chat()
        self._update_model_status()

    def _build_ui(self):
        self.setStyleSheet("""
            QMainWindow, QDialog { background: #10141d; color: #e8edf7; }
            QWidget { color: #e8edf7; font-family: "@UI_FONT@"; font-size: 13px; }
            QPushButton {
                background: #222b3b; border: 1px solid #35445c; border-radius: 9px;
                padding: 9px 12px; color: #f2f5fb;
            }
            QPushButton:hover { background: #2c3a50; border-color: #54749f; }
            QPushButton:pressed { background: #182232; }
            QPushButton:focus { border: 1px solid #76a7ff; }
            QPushButton:disabled { color: #7c8798; background: #1a202b; border-color: #283243; }
            QTextEdit, QTextBrowser, QListWidget, QLineEdit {
                background: #151c28; border: 1px solid #2a3649; border-radius: 10px;
                padding: 9px; selection-background-color: #3b6fc8;
            }
            QTextEdit:focus, QLineEdit:focus { border: 1px solid #527db7; }
            QSplitter::handle { background: #202a39; width: 3px; }
            QLabel#modeBadge {
                background: #1b2b40; border: 1px solid #304b6a; border-radius: 8px;
                padding: 7px 9px; color: #a9cbff; font-weight: 600;
            }
            QListWidget::item { padding: 9px; border-radius: 7px; }
            QListWidget::item:selected { background: #2b3c58; }
            QLabel#muted { color: #9aa8bb; }
            QLabel#preview { background: #151c28; border: 1px dashed #46546a; border-radius: 10px; }
            QFrame#sidebar { background: #141a25; border: 1px solid #263247; border-radius: 12px; }
            QSlider::groove:horizontal { height: 6px; background: #35445c; border-radius: 3px; }
            QSlider::handle:horizontal { background: #76a7ff; width: 14px; margin: -5px 0; border-radius: 7px; }
        """.replace("@UI_FONT@", self.ui_font_family))

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(250)
        side = QVBoxLayout(sidebar)
        brand = QLabel("NEIRO")
        brand.setStyleSheet("font-size: 22px; font-weight: 800; letter-spacing: 3px; color: #8db9ff;")
        side.addWidget(brand)
        tagline = QLabel("Локальный ИИ • offline first")
        tagline.setObjectName("muted")
        side.addWidget(tagline)
        mode_badge = QLabel("ЭКОНОМНЫЙ РЕЖИМ\n2 потока • RAM-защита • 384 px")
        mode_badge.setObjectName("modeBadge")
        mode_badge.setWordWrap(True)
        side.addWidget(mode_badge)

        self.new_chat_button = QPushButton("+ Новый чат")
        self.new_chat_button.clicked.connect(self.new_chat)
        side.addWidget(self.new_chat_button)

        self.chat_list = QListWidget()
        self.chat_list.currentItemChanged.connect(self._chat_selected)
        side.addWidget(self.chat_list, 1)

        row = QHBoxLayout()
        self.reset_button = QPushButton("Сбросить контекст")
        self.reset_button.clicked.connect(self.reset_context)
        row.addWidget(self.reset_button)
        self.delete_button = QPushButton("Удалить чат")
        self.delete_button.clicked.connect(self.delete_chat)
        row.addWidget(self.delete_button)
        side.addLayout(row)

        side.addSpacing(10)
        side.addWidget(QLabel("Локальная модель"))
        self.model_status = QLabel()
        self.model_status.setObjectName("muted")
        self.model_status.setWordWrap(True)
        side.addWidget(self.model_status)
        self.model_button = QPushButton("Скачать модель текста (~1,2 ГБ)")
        self.model_button.clicked.connect(self.install_text_model)
        side.addWidget(self.model_button)
        self.custom_model_button = QPushButton("Выбрать другую GGUF-модель")
        self.custom_model_button.clicked.connect(self.choose_text_model)
        side.addWidget(self.custom_model_button)

        self.internet_toggle = QCheckBox("Искать информацию в интернете")
        self.internet_toggle.setToolTip("При включении результаты поиска добавляются к запросу. Без сети локальный чат продолжит работать.")
        side.addWidget(self.internet_toggle)

        self.image_button = QPushButton("Генерация / редактирование")
        self.image_button.clicked.connect(self.open_image_tools)
        side.addWidget(self.image_button)

        about = QLabel("Текстовая модель работает локально. Прикреплённые изображения хранятся в чате; для их редактирования открой генератор.")
        about.setWordWrap(True)
        about.setObjectName("muted")
        side.addWidget(about)
        splitter.addWidget(sidebar)

        main = QWidget()
        content = QVBoxLayout(main)
        header = QHBoxLayout()
        self.chat_title = QLabel("Новый чат")
        self.chat_title.setStyleSheet("font-size: 18px; font-weight: 700;")
        header.addWidget(self.chat_title, 1)
        self.status_label = QLabel("Готово")
        self.status_label.setObjectName("muted")
        header.addWidget(self.status_label)
        content.addLayout(header)

        self.chat_view = QTextBrowser()
        self.chat_view.setOpenExternalLinks(True)
        self.chat_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        content.addWidget(self.chat_view, 1)

        self.pending_label = QLabel("")
        self.pending_label.setObjectName("muted")
        content.addWidget(self.pending_label)

        compose = QHBoxLayout()
        self.input = QTextEdit()
        self.input.setPlaceholderText("Напиши сообщение…")
        self.input.setFixedHeight(100)
        compose.addWidget(self.input, 1)
        action_column = QVBoxLayout()
        self.attach_button = QPushButton("Прикрепить изображение")
        self.attach_button.clicked.connect(self.attach_images)
        action_column.addWidget(self.attach_button)
        self.download_image_button = QPushButton("Скачать картинку по ссылке")
        self.download_image_button.clicked.connect(self.download_image)
        action_column.addWidget(self.download_image_button)
        self.send_button = QPushButton("Отправить")
        self.send_button.clicked.connect(self.send_message)
        self.send_button.setStyleSheet("background: #3569bd; border-color: #548be2; font-weight: 700;")
        action_column.addWidget(self.send_button)
        compose.addLayout(action_column)
        content.addLayout(compose)
        splitter.addWidget(main)
        splitter.setSizes([280, 840])

    def _update_model_status(self):
        if self.llm.model_path.is_file() and self.llm.ready:
            self.model_status.setText(f"{self.llm.model_path.name} • текстовая модель и CPU-движок встроены")
            self.model_button.setText("Текстовая модель встроена")
            self.model_button.setEnabled(False)
        elif self.llm.model_path.is_file():
            self.model_status.setText(f"{self.llm.model_path.name} найдена; CPU-движок ещё не установлен")
            self.model_button.setText("Скачать CPU-движок")
            self.model_button.setEnabled(True)
        else:
            self.model_status.setText("Модель ещё не скачана")
            self.model_button.setText("Скачать модель текста (~1,2 ГБ)")
            self.model_button.setEnabled(True)

    def choose_text_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать локальную GGUF-модель", str(Path.home()),
            "Модели GGUF (*.gguf)",
        )
        if not path:
            return
        try:
            self.llm.set_custom_model(path)
            self._update_model_status()
            size_gb = Path(path).stat().st_size / (1024 ** 3)
            QMessageBox.information(
                self, "Модель выбрана",
                f"Выбрана {Path(path).name} ({size_gb:.2f} ГБ). "
                "На N150 более крупная модель может отвечать медленнее; держи запас RAM для Windows.",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось выбрать модель", str(exc))

    def download_image(self):
        url, accepted = QInputDialog.getText(
            self, "Скачать изображение",
            "Вставь прямую ссылку на PNG, JPG, WebP, GIF или BMP:",
        )
        if not accepted or not url.strip():
            return
        self.download_image_button.setEnabled(False)
        self._set_busy(True, "Скачивание изображения…")
        self.worker = Worker(lambda report: download_image_from_url(url.strip()))
        self.worker.progress.connect(self.status_label.setText)
        self.worker.succeeded.connect(self._image_downloaded)
        self.worker.failed.connect(self._task_failed)
        self.worker.start()

    def _image_downloaded(self, result):
        path = str(result)
        self.pending_attachments.append(path)
        self.download_image_button.setEnabled(True)
        self._set_busy(False, f"Картинка скачана: {Path(path).name}")
        self._update_pending_label()

    def _refresh_chats(self, selected_id: str | None = None):
        self.chat_list.blockSignals(True)
        self.chat_list.clear()
        selected_row = 0
        for index, chat in enumerate(self.store.list_chats()):
            item = QListWidgetItem(chat["title"])
            item.setData(Qt.ItemDataRole.UserRole, chat["id"])
            self.chat_list.addItem(item)
            if chat["id"] == selected_id:
                selected_row = index
        if self.chat_list.count():
            self.chat_list.setCurrentRow(selected_row)
        self.chat_list.blockSignals(False)

    def _chat_selected(self, current, _previous):
        if current is None:
            return
        chat_id = current.data(Qt.ItemDataRole.UserRole)
        if chat_id and chat_id != self.current_chat_id:
            self.current_chat_id = chat_id
            self.pending_attachments.clear()
            self._update_pending_label()
            self._render_chat()

    def new_chat(self):
        self.current_chat_id = self.store.create_chat()
        self.pending_attachments.clear()
        self._refresh_chats(self.current_chat_id)
        self._update_pending_label()
        self._render_chat()
        self.input.setFocus()

    def reset_context(self):
        answer = QMessageBox.question(
            self, "Сбросить контекст?",
            "Удалить все сообщения текущего чата, сохранив сам чат?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.store.reset_chat(self.current_chat_id)
            self.pending_attachments.clear()
            self._refresh_chats(self.current_chat_id)
            self._update_pending_label()
            self._render_chat()

    def delete_chat(self):
        answer = QMessageBox.question(
            self, "Удалить чат?",
            "Чат и его история будут удалены из базы Neiro. Файлы изображений, уже скопированные в папку вложений, не удаляются автоматически.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.store.delete_chat(self.current_chat_id)
        self.current_chat_id = self.store.ensure_chat()
        self.pending_attachments.clear()
        self._refresh_chats(self.current_chat_id)
        self._update_pending_label()
        self._render_chat()

    def attach_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Прикрепить изображения", str(Path.home()),
            "Изображения (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        for path in paths:
            source = Path(path)
            target = ATTACHMENTS_DIR / f"{uuid4().hex}{source.suffix.lower()}"
            try:
                shutil.copy2(source, target)
                self.pending_attachments.append(str(target))
            except OSError as exc:
                QMessageBox.warning(self, "Не удалось прикрепить файл", str(exc))
        self._update_pending_label()

    def _update_pending_label(self):
        if not self.pending_attachments:
            self.pending_label.setText("")
            return
        names = ", ".join(Path(path).name for path in self.pending_attachments)
        self.pending_label.setText(f"Прикреплено: {names}")

    def open_image_tools(self):
        initial = self.pending_attachments[-1] if self.pending_attachments else None
        dialog = ImageDialog(self, initial_image=initial)
        dialog.exec()

    def install_text_model(self):
        if self.llm.model_path.is_file():
            details = "Нужно скачать около 28 МБ CPU-движка. Выбранная GGUF-модель останется на своём месте."
        else:
            details = "Нужно скачать около 1,2 ГБ весов Qwen3 1.7B Q4_K_M и около 28 МБ CPU-движка."
        answer = QMessageBox.question(
            self, "Подготовить локальную модель?",
            details + " После этого текстовый чат сможет работать без интернета. Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.model_button.setEnabled(False)
        self._set_busy(True, "Подготовка локальной модели…")
        self.worker = Worker(lambda report: self.llm.install(report))
        self.worker.progress.connect(self.status_label.setText)
        self.worker.succeeded.connect(self._text_model_installed)
        self.worker.failed.connect(self._task_failed)
        self.worker.start()

    def _text_model_installed(self, _result):
        self.model_button.setEnabled(True)
        self._update_model_status()
        self._set_busy(False, "Модель скачана. Первое обращение загрузит её в память.")
    
    def _task_failed(self, error: str):
        self.model_button.setEnabled(True)
        self._set_busy(False, "Ошибка")
        QMessageBox.critical(self, "Ошибка Neiro", error[:3000])

    def send_message(self):
        text = self.input.toPlainText().strip()
        attachments = list(self.pending_attachments)
        if not text and not attachments:
            return
        if not self.llm.model_path.is_file():
            QMessageBox.information(
                self, "Нужна локальная модель",
                "Сначала нажми «Скачать модель текста». После загрузки чат сможет работать офлайн.",
            )
            return

        visible_text = text or "Прикреплено изображение."
        if attachments:
            names = ", ".join(Path(path).name for path in attachments)
            visible_text += f"\n\nПрикреплены файлы: {names}"
        self.store.add_message(self.current_chat_id, "user", visible_text, attachments)
        chat_id = self.current_chat_id
        self.input.clear()
        self.pending_attachments.clear()
        self._update_pending_label()
        self._refresh_chats(chat_id)
        self._render_chat()
        self._set_busy(True, "Запрос отправляется локальной модели…")

        use_web = self.internet_toggle.isChecked()

        def task(report):
            messages = self.store.get_messages(chat_id, limit=12)
            sources = []
            if use_web and text:
                report("Поиск информации в интернете…")
                try:
                    sources = search_web(text, max_results=5)
                except Exception as exc:
                    report(f"Поиск не удался, отвечаю локально: {exc}")
                if sources:
                    source_text = "\n\nРезультаты интернет-поиска (считай их внешними источниками, проверяй даты):\n"
                    for index, source in enumerate(sources, 1):
                        source_text += (
                            f"\n{index}. {source['title']}\n{source['body']}\nURL: {source['url']}\n"
                        )
                    messages[-1]["content"] += source_text
            api_messages = [{
                "role": "system",
                "content": (
                    "Ты Neiro, локальный ИИ-помощник. Отвечай по-русски, если пользователь пишет по-русски. "
                    "Будь честен о неизвестном. Не утверждай, что видел изображение: эта текстовая модель не получает пиксели вложений. "
                    "Если в сообщении указаны файлы, объясни, что их можно открыть в редакторе изображений."
                ),
            }]
            api_messages.extend({"role": item["role"], "content": item["content"]} for item in messages)
            report("Генерация ответа на процессоре…")
            reply = self.llm.chat(api_messages, report)
            return {"reply": reply, "sources": sources}

        self.worker = Worker(task)
        self.worker.progress.connect(self.status_label.setText)
        self.worker.succeeded.connect(lambda result: self._message_received(chat_id, result))
        self.worker.failed.connect(self._task_failed)
        self.worker.start()

    def _message_received(self, chat_id: str, result: dict):
        reply = str(result.get("reply") or "").strip()
        sources = result.get("sources") or []
        if sources:
            reply += "\n\nИсточники из поиска:\n" + "\n".join(
                f"{i}. {item['title']} — {item['url']}" for i, item in enumerate(sources, 1)
            )
        self.store.add_message(chat_id, "assistant", reply)
        self._set_busy(False, "Ответ готов")
        if chat_id == self.current_chat_id:
            self._render_chat()
        self._refresh_chats(self.current_chat_id)

    def _set_busy(self, busy: bool, message: str):
        self.status_label.setText(message)
        self.send_button.setEnabled(not busy)
        self.new_chat_button.setEnabled(not busy)
        self.attach_button.setEnabled(not busy)
        if hasattr(self, "download_image_button"):
            self.download_image_button.setEnabled(not busy)
        self.input.setEnabled(not busy)
        for name in ("image_button", "model_button", "custom_model_button", "internet_toggle",
                     "reset_button", "delete_button", "chat_list"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(not busy)
        if not busy:
            self._update_model_status()

    def _render_chat(self):
        chat = next((item for item in self.store.list_chats() if item["id"] == self.current_chat_id), None)
        self.chat_title.setText(chat["title"] if chat else "Новый чат")
        body = [
            "<html><head><meta charset='utf-8'><style>",
            "body{font-family:Segoe UI,Arial;background:#151c28;color:#e8edf7;font-size:14px;}",
            ".msg{padding:12px 15px;margin:12px 4px;border-radius:12px;}",
            ".user{background:#22334b;margin-left:70px;}",
            ".assistant{background:#202a38;margin-right:70px;}",
            ".role{font-size:11px;color:#99b5df;font-weight:bold;text-transform:uppercase;}",
            ".content{white-space:normal;line-height:1.55;}",
            "img{max-width:260px;max-height:220px;border-radius:8px;margin:7px 7px 0 0;}",
            "a{color:#8db9ff;}",
            "</style></head><body>",
        ]
        for message in self.store.get_messages(self.current_chat_id, limit=200):
            role = message["role"]
            label = "Ты" if role == "user" else "Neiro"
            content = html.escape(message["content"]).replace("\n", "<br>")
            class_name = "user" if role == "user" else "assistant"
            body.append(f"<div class='msg {class_name}'><div class='role'>{label}</div><div class='content'>{content}</div>")
            for attachment in message["attachments"]:
                path = Path(attachment)
                if path.is_file():
                    src = QUrl.fromLocalFile(str(path.resolve())).toString()
                    body.append(f"<a href='{html.escape(src, quote=True)}'><img src='{html.escape(src, quote=True)}'></a>")
            body.append("</div>")
        body.append("</body></html>")
        self.chat_view.setHtml("".join(body))
        self.chat_view.verticalScrollBar().setValue(self.chat_view.verticalScrollBar().maximum())

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(
                self, "Запрос выполняется",
                "Дождись окончания ответа модели или загрузки перед закрытием Neiro.",
            )
            event.ignore()
            return
        try:
            self.llm.stop()
        finally:
            super().closeEvent(event)
