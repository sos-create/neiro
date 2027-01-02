from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from collections.abc import Callable
from mss import mss
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QKeySequence, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QKeySequenceEdit,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .actions import COMMAND_HELP, is_general_question, parse_app_command
from .capture import capture_single_frame
from .commands import RussianCommandProcessor
from .display_mode import detect_display_mode
from .hotkeys import (
    DEFAULT_HOTKEYS,
    HOTKEY_NAMES,
    HOTKEY_TITLES,
    GlobalHotkeys,
    load_hotkey_settings,
    parse_hotkey_sequence,
    save_hotkey_settings,
    validate_hotkeys,
)
from .overlay import GameOverlay
from .quick_input import QuickInputOverlay
from .models import ModelManager, voice_model_path
from .models_setup import download_voice_tiny
from .paths import snapshot_dir
from .search import search_web
from .storage import ProfileStore
from .voice import PushToTalkRecorder


class _Signals(QObject):
    task_result = Signal(str, object)
    task_error = Signal(str)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("BDO Ninja Assistant")
        self.resize(1120, 740)
        self.setMinimumSize(900, 620)

        self.store = ProfileStore()
        self.commands = RussianCommandProcessor(self.store)
        self.models = ModelManager(default_timeout=120)
        self.recorder = PushToTalkRecorder()
        self._signals = _Signals(self)
        self._signals.task_result.connect(self._on_task_result)
        self._signals.task_error.connect(self._on_task_error)
        self._busy = False
        self._last_audio: Path | None = None
        self._last_assistant_message = (
            "Помощник готов. Команда /help показывает доступные команды."
        )
        self.overlay = GameOverlay()
        self.quick_input = QuickInputOverlay()
        self.quick_input.submitted.connect(self._submit_quick_input)

        root = QWidget(self)
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title_stack = QVBoxLayout()
        title = QLabel("BDO NINJA ASSISTANT")
        title.setObjectName("heading")
        subtitle = QLabel("Локальный центр управления персонажем · без автоматического управления игрой")
        subtitle.setObjectName("subtitle")
        title_stack.addWidget(title)
        title_stack.addWidget(subtitle)
        header.addLayout(title_stack)
        header.addStretch(1)
        self.state_label = QLabel("ГОТОВ · МОДЕЛИ ВЫГРУЖЕНЫ")
        self.state_label.setObjectName("state")
        header.addWidget(self.state_label)
        layout.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(14)

        left_panel = QFrame()
        left_panel.setObjectName("panel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        output_title = QLabel("СООБЩЕНИЯ И ПОДСКАЗКИ")
        output_title.setObjectName("sectionTitle")
        left_layout.addWidget(output_title)

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setAcceptRichText(False)
        self.output.setPlaceholderText("Здесь будут ответы помощника, результаты поиска и распознанные сведения.")
        self.output.setObjectName("output")
        left_layout.addWidget(self.output, 1)

        input_row = QHBoxLayout()
        self.command_input = QLineEdit()
        self.command_input.setPlaceholderText(
            "Команда или вопрос: /help, /overlay show, /screen mode, «как играть за Ниндзя?»"
        )
        self.command_input.returnPressed.connect(self._send_command)
        self.send_button = QPushButton("Отправить")
        self.send_button.setObjectName("primary")
        self.send_button.clicked.connect(self._send_command)
        input_row.addWidget(self.command_input, 1)
        input_row.addWidget(self.send_button)
        left_layout.addLayout(input_row)

        actions = QHBoxLayout()
        self.snapshot_button = QPushButton("Посмотреть экран")
        self.snapshot_button.clicked.connect(self._request_snapshot)
        self.voice_button = QPushButton("Удерживай для голоса")
        self.voice_button.setToolTip("Нажми и удерживай, говори по-русски, отпусти для распознавания.")
        self.voice_button.pressed.connect(self._start_voice)
        self.voice_button.released.connect(self._stop_voice)
        self.search_button = QPushButton("Найти в интернете")
        self.search_button.clicked.connect(self._search)
        actions.addWidget(self.snapshot_button)
        actions.addWidget(self.voice_button)
        actions.addWidget(self.search_button)
        left_layout.addLayout(actions)

        display_actions = QHBoxLayout()
        self.overlay_show_button = QPushButton("Показать поверх игры")
        self.overlay_show_button.clicked.connect(self._show_overlay)
        self.overlay_hide_button = QPushButton("Скрыть оверлей")
        self.overlay_hide_button.clicked.connect(self._hide_overlay)
        self.display_mode_button = QPushButton("Проверить режим экрана")
        self.display_mode_button.clicked.connect(self._check_display_mode)
        display_actions.addWidget(self.overlay_show_button)
        display_actions.addWidget(self.overlay_hide_button)
        display_actions.addWidget(self.display_mode_button)
        left_layout.addLayout(display_actions)

        self.display_mode_label = QLabel("Режим окна: ещё не проверен")
        self.display_mode_label.setObjectName("muted")
        self.display_mode_label.setWordWrap(True)
        left_layout.addWidget(self.display_mode_label)

        hotkey_header = QHBoxLayout()
        hotkey_title = QLabel("ГОРЯЧИЕ КЛАВИШИ")
        hotkey_title.setObjectName("sectionTitle")
        hotkey_header.addWidget(hotkey_title)
        hotkey_header.addStretch(1)
        self.hotkey_settings_button = QPushButton("Настроить")
        self.hotkey_settings_button.clicked.connect(self._configure_hotkeys)
        hotkey_header.addWidget(self.hotkey_settings_button)
        left_layout.addLayout(hotkey_header)

        self.hotkey_status_label = QLabel()
        self.hotkey_status_label.setObjectName("muted")
        self.hotkey_status_label.setWordWrap(True)
        left_layout.addWidget(self.hotkey_status_label)

        content.addWidget(left_panel, 7)

        side_panel = QFrame()
        side_panel.setObjectName("panel")
        side_panel.setMinimumWidth(280)
        side_layout = QVBoxLayout(side_panel)
        side_layout.setSpacing(9)

        profile_title = QLabel("ПРОФИЛЬ ПЕРСОНАЖА")
        profile_title.setObjectName("sectionTitle")
        side_layout.addWidget(profile_title)

        self.profile_values: dict[str, QLabel] = {}
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        for key, caption in (
            ("character_name", "Имя"),
            ("game_class", "Класс"),
            ("specialization", "Специализация"),
            ("level", "Уровень"),
            ("location", "Локация"),
            ("ap", "AP"),
            ("dp", "DP"),
            ("skill_points", "Очки навыков"),
        ):
            value = QLabel("—")
            value.setObjectName("profileValue")
            value.setWordWrap(True)
            self.profile_values[key] = value
            label = QLabel(caption)
            label.setObjectName("muted")
            form.addRow(label, value)
        side_layout.addLayout(form)

        self.specialization = QComboBox()
        self.specialization.addItems(["Не выбрана", "Наследие", "Пробуждение"])
        self.specialization.currentTextChanged.connect(self._specialization_changed)
        side_layout.addWidget(QLabel("Быстрая настройка специализации"))
        side_layout.addWidget(self.specialization)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setObjectName("divider")
        side_layout.addWidget(divider)

        side_layout.addWidget(QLabel("ЭКИПИРОВКА"))
        self.equipment_label = QLabel("Экипировка пока не указана.")
        self.equipment_label.setWordWrap(True)
        self.equipment_label.setObjectName("body")
        side_layout.addWidget(self.equipment_label)

        side_layout.addWidget(QLabel("РЕСУРСЫ"))
        self.resources_label = QLabel("Ресурсы пока не указаны.")
        self.resources_label.setWordWrap(True)
        self.resources_label.setObjectName("body")
        side_layout.addWidget(self.resources_label)

        side_layout.addWidget(QLabel("КВЕСТЫ"))
        self.quests_label = QLabel("Квесты пока не указаны.")
        self.quests_label.setWordWrap(True)
        self.quests_label.setObjectName("body")
        side_layout.addWidget(self.quests_label)
        side_layout.addStretch(1)

        self.monitor = QSpinBox()
        self.monitor.setRange(0, 15)
        self.monitor.setPrefix("Монитор ")
        self._detect_monitors()
        monitor_row = QHBoxLayout()
        monitor_row.addWidget(QLabel("Снимок с:"))
        monitor_row.addWidget(self.monitor)
        side_layout.addLayout(monitor_row)

        self.memory_label = QLabel(
            "Модели находятся на диске и загружаются по одной только на время задачи."
        )
        self.memory_label.setWordWrap(True)
        self.memory_label.setObjectName("muted")
        side_layout.addWidget(self.memory_label)

        self.download_voice_button = QPushButton("Скачать модель русской речи")
        self.download_voice_button.clicked.connect(self._download_voice_model)
        side_layout.addWidget(self.download_voice_button)

        warning = QLabel(
            "Важно: разрешение Pearl Abyss на сторонний снимок экрана не подтверждено. "
            "Не используй приложение одновременно с BDO до ответа поддержки."
        )
        warning.setWordWrap(True)
        warning.setObjectName("warning")
        side_layout.addWidget(warning)
        content.addWidget(side_panel, 3)
        layout.addLayout(content, 1)

        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #10141c; color: #e8edf5; }
            QLabel#heading { font-size: 22px; font-weight: 700; letter-spacing: 2px; }
            QLabel#subtitle { color: #91a0b6; font-size: 11px; }
            QLabel#state { color: #81d8ad; font-size: 10px; font-weight: 700; }
            QFrame#panel { background: #191f2b; border: 1px solid #293346; border-radius: 12px; }
            QLabel#sectionTitle { color: #9fb5d4; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
            QLabel#muted { color: #91a0b6; font-size: 10px; }
            QLabel#profileValue { color: #f0f4fa; font-size: 12px; font-weight: 600; }
            QLabel#body { color: #bac5d5; font-size: 11px; }
            QLabel#warning { color: #f1c47b; background: #302719; border: 1px solid #604b2c; padding: 9px; border-radius: 8px; font-size: 10px; }
            QTextEdit#output { background: #0b0e14; border: 1px solid #303a4d; border-radius: 8px; padding: 10px; color: #dce5f2; font-size: 12px; }
            QLineEdit, QComboBox, QSpinBox { background: #222b3a; border: 1px solid #37465f; padding: 8px; border-radius: 6px; min-height: 20px; }
            QPushButton { background: #2a3445; border: 1px solid #3a4860; padding: 9px 12px; border-radius: 7px; }
            QPushButton:hover { background: #35435a; }
            QPushButton:disabled { color: #677387; background: #202734; }
            QPushButton#primary { background: #285d56; border-color: #347d70; font-weight: 600; }
            QPushButton#primary:hover { background: #327368; }
            QFrame#divider { color: #303b4e; }
            """
        )

        self._append(
            "Помощник запущен. Экран не анализируется в фоне. "
            "Сообщи уровень, локацию, AP/DP, экипировку и ресурсы — данные сохранятся локально. "
            "Спросить о сохранённых данных можно обычной фразой: «покажи мою экипировку»."
        )
        self.hotkey_handlers = {
            "show_input": self._show_quick_input,
            "toggle_voice": self._toggle_voice_hotkey,
            "toggle_overlay": self._toggle_overlay_hotkey,
            "hide_overlay": self._hide_overlay,
        }
        self.hotkey_config = load_hotkey_settings()
        self.hotkeys = GlobalHotkeys(self.hotkey_handlers, self.hotkey_config)
        hotkey_status = self.hotkeys.install(QApplication.instance())
        self._update_hotkey_status(hotkey_status)

        self._refresh_profile()

    def _update_hotkey_status(self, status: list[str] | None = None) -> None:
        active = {item.name: item.label for item in self.hotkeys.hotkeys}
        lines = [
            f"Вопрос — {active['show_input']} · Голос — {active['toggle_voice']}",
            f"Ответы — {active['toggle_overlay']} · Скрыть — {active['hide_overlay']}",
        ]
        registration = self.hotkeys.status if status is None else status
        failures = [item for item in registration if "не зарегистрировано" in item]
        if failures:
            lines.append("Не удалось зарегистрировать: " + "; ".join(failures))
        elif registration and "только в Windows" in registration[0]:
            lines.append(registration[0])
        self.hotkey_status_label.setText("\n".join(lines))

    def _configure_hotkeys(self) -> None:
        previous_hotkeys = self.hotkeys.hotkeys
        self.hotkeys.close()

        dialog = QDialog(self)
        dialog.setWindowTitle("Настройка горячих клавиш")
        dialog.setMinimumWidth(430)
        layout = QVBoxLayout(dialog)

        hint = QLabel(
            "Выбери сочетание для каждого действия. Используются Ctrl+Shift и одна "
            "латинская буква или цифра. Перед записью включи английскую раскладку. "
            "Alt и системная клавиша Win отключены, чтобы снизить риск пересечения "
            "с игровыми командами."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        current = {item.name: item for item in previous_hotkeys}
        editors = {}
        form = QFormLayout()
        form.setVerticalSpacing(10)
        for name in HOTKEY_NAMES:
            editor = QKeySequenceEdit(QKeySequence(current[name].label), dialog)
            editor.setMaximumSequenceLength(1)
            editors[name] = editor
            form.addRow(HOTKEY_TITLES[name], editor)
        layout.addLayout(form)

        footer = QHBoxLayout()
        defaults_button = QPushButton("По умолчанию")
        footer.addWidget(defaults_button)
        footer.addStretch(1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        footer.addWidget(buttons)
        layout.addLayout(footer)

        selected_hotkeys = None

        def reset_defaults() -> None:
            defaults = {item.name: item for item in DEFAULT_HOTKEYS}
            for name, editor in editors.items():
                editor.setKeySequence(QKeySequence(defaults[name].label))

        def apply_settings() -> None:
            nonlocal selected_hotkeys
            try:
                selected = tuple(
                    parse_hotkey_sequence(
                        name,
                        editor.keySequence().toString(QKeySequence.SequenceFormat.PortableText),
                    )
                    for name, editor in editors.items()
                )
                selected = validate_hotkeys(selected)
            except ValueError as exc:
                QMessageBox.warning(dialog, "Неподходящее сочетание", str(exc))
                return

            try:
                save_hotkey_settings(selected)
            except OSError as exc:
                QMessageBox.critical(
                    dialog,
                    "Не удалось сохранить настройки",
                    "Сочетания не изменены: " + str(exc),
                )
                return

            selected_hotkeys = selected
            dialog.accept()

        defaults_button.clicked.connect(reset_defaults)
        buttons.accepted.connect(apply_settings)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()

        active_hotkeys = selected_hotkeys or previous_hotkeys
        self.hotkey_config = active_hotkeys
        status = self.hotkeys.reconfigure(QApplication.instance(), active_hotkeys)
        self._update_hotkey_status(status)
        if selected_hotkeys is not None:
            self._append("Горячие клавиши обновлены. Перезапуск программы не требуется.")

    def _detect_monitors(self) -> None:
        try:
            with mss() as capture:
                count = max(1, len(capture.monitors) - 1)
            self.monitor.setRange(0, count - 1)
        except (OSError, RuntimeError):
            self.monitor.setRange(0, 0)

    def _append(self, message: str) -> None:
        cursor = self.output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(message + "\n\n")
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()

    def _send_command(self) -> None:
        text = self.command_input.text().strip()
        if not text:
            return
        self.command_input.clear()
        self._append("Ты: " + text)

        action = parse_app_command(text)
        if action is not None:
            self._handle_app_command(action)
            return

        try:
            saved_answer = self.commands.answer_saved_question(text)
            if saved_answer is not None:
                self._reply(saved_answer.reply)
                self._refresh_profile()
                return

            if is_general_question(text):
                self._start_search(text)
                return

            result = self.commands.process(text)
            self._reply(result.reply)
            self._refresh_profile()
        except (ValueError, OSError, RuntimeError) as exc:
            self._append("Ошибка обработки: " + str(exc))

    def _reply(self, message: str) -> None:
        self._last_assistant_message = message.strip()
        self._append("Помощник: " + message)
        if self.overlay.isVisible():
            self.overlay.show_message(message, self.monitor.value())

    def _handle_app_command(self, action: Any) -> None:
        if action.name == "help":
            self._reply(COMMAND_HELP)
            return
        if action.name == "unknown":
            self._reply(
                "Неизвестная команда. Напиши /help. Например: /overlay show или /screen mode."
            )
            return
        if action.name == "search":
            self._start_search(action.argument)
            return
        if action.name == "note":
            try:
                result = self.commands.save_note(action.argument)
                self._reply(result.reply)
            except (ValueError, OSError, RuntimeError) as exc:
                self._append("Ошибка сохранения заметки: " + str(exc))
            return
        if action.name == "screen_mode":
            self._check_display_mode()
            return
        if action.name == "overlay_hide":
            self._hide_overlay()
            return
        if action.name == "overlay_toggle":
            if self.overlay.isVisible():
                self._hide_overlay()
            else:
                self._show_overlay()
            return
        if action.name in {"overlay_show", "overlay_text"}:
            message = (
                action.argument
                if action.name == "overlay_text"
                else self._last_assistant_message
            )
            self.overlay.show_message(message, self.monitor.value())
            self._append(
                "Оверлей показан поверх обычных окон. Для BDO предпочтителен режим Borderless; "
                "эксклюзивный Fullscreen может скрыть внешнюю панель."
            )
            return

    def _show_overlay(self) -> None:
        self.overlay.show_message(self._last_assistant_message, self.monitor.value())
        self._append(
            "Оверлей включён поверх рабочего стола и Borderless. "
            "Игру сворачивать не нужно. Эксклюзивный Fullscreen может скрыть внешнюю панель."
        )

    def _show_quick_input(self) -> None:
        if self.recorder.is_recording:
            self.overlay.show_message(
                "Сначала заверши голосовую запись сочетанием Ctrl+Shift+F12.",
                self.monitor.value(),
            )
            return
        if self._busy:
            self.overlay.show_message(
                "Помощник занят. Дождись завершения текущего запроса.",
                self.monitor.value(),
            )
            return
        self.overlay.show_message(
            "Открыта строка вопроса. Введи текст и нажми Enter.",
            self.monitor.value(),
        )
        self.quick_input.show_input(self.monitor.value())

    def _submit_quick_input(self, text: str) -> None:
        value = text.strip()
        if not value:
            return
        self.overlay.show_message(
            "Запрос принят. Подготавливаю ответ…",
            self.monitor.value(),
        )
        self.command_input.setText(value)
        self._send_command()

    def _toggle_voice_hotkey(self) -> None:
        if self.quick_input.isVisible():
            self.quick_input.cancel()
        if self.recorder.is_recording:
            self._stop_voice()
        else:
            self._start_voice()

    def _toggle_overlay_hotkey(self) -> None:
        if self.overlay.isVisible():
            self._hide_overlay()
        else:
            self._show_overlay()

    def _hide_overlay(self) -> None:
        self.overlay.hide_overlay()
        self._append("Оверлей скрыт.")

    def _check_display_mode(self) -> None:
        info = detect_display_mode()
        self.display_mode_label.setText("Режим окна: " + info.label)
        self._reply(info.report)

    def _specialization_changed(self, value: str) -> None:
        if value not in {"Наследие", "Пробуждение"}:
            return
        self.store.update_profile({"specialization": value})
        self._refresh_profile()

    def _refresh_profile(self) -> None:
        profile = self.store.get_profile()
        for field, label in self.profile_values.items():
            value = profile.get(field)
            label.setText("—" if value in (None, "") else str(value))

        specialization = profile.get("specialization") or ""
        desired = specialization if specialization in {"Наследие", "Пробуждение"} else "Не выбрана"
        self.specialization.blockSignals(True)
        self.specialization.setCurrentText(desired)
        self.specialization.blockSignals(False)

        equipment = self.store.get_equipment()
        self.equipment_label.setText(
            "\n".join(f"{item['slot']}: {item['item_name']}" for item in equipment[-8:])
            or "Экипировка пока не указана."
        )
        resources = self.store.get_resources()
        self.resources_label.setText(
            "\n".join(f"{item['name']}: {item['amount']:g} {item['unit']}" for item in resources[:8])
            or "Ресурсы пока не указаны."
        )
        quests = self.store.get_quests()
        self.quests_label.setText(
            "\n".join(f"{item['name']} — {item['status']}" for item in quests[:6])
            or "Квесты пока не указаны."
        )

    def _request_snapshot(self) -> None:
        if self._busy or self.recorder.is_recording:
            self._append("Диспетчер или микрофон занят. Дождись завершения текущего действия.")
            return
        self._append("Снимок экрана запрошен. Приложение временно скроется и захватит один кадр.")
        self.hide()
        QTimer.singleShot(350, self._take_snapshot)

    def _take_snapshot(self) -> None:
        try:
            info = capture_single_frame(
                self.monitor.value(),
                snapshot_dir() / "latest.png",
            )
            self.showNormal()
            self.raise_()
            self.activateWindow()
            self._append(
                f"Снимок сохранён: {info.source_width}×{info.source_height} → "
                f"{info.output_width}×{info.output_height}. Непрерывного захвата нет."
            )
            self._start_task(
                "ocr",
                lambda: self.models.run_task(
                    "ocr",
                    {"image_path": str(info.path)},
                    timeout=180,
                ),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self.showNormal()
            self.raise_()
            self._append("Не удалось сделать снимок: " + str(exc))

    def _start_voice(self) -> None:
        if self._busy:
            return
        try:
            self.recorder.start()
            self._set_recording_controls(True)
            self.state_label.setText("ИДЁТ ЗАПИСЬ · ПОВТОРНО НАЖМИ Ctrl+Shift+F12 ДЛЯ ЗАВЕРШЕНИЯ")
            self.overlay.show_message(
                "Слушаю… Повторно нажми Ctrl+Shift+F12, чтобы распознать вопрос.",
                self.monitor.value(),
            )
        except (RuntimeError, OSError) as exc:
            self._append("Голосовой ввод: " + str(exc))
            self.overlay.show_message("Ошибка голосового ввода: " + str(exc), self.monitor.value())

    def _stop_voice(self) -> None:
        if not self.recorder.is_recording:
            return
        destination = snapshot_dir() / f"voice-{int(time.time() * 1000)}.wav"
        try:
            audio_path = self.recorder.stop(destination)
        except (RuntimeError, OSError) as exc:
            self._set_recording_controls(False)
            self._append("Голосовой ввод: " + str(exc))
            self.overlay.show_message("Голосовой ввод: " + str(exc), self.monitor.value())
            self.state_label.setText("ГОТОВ · МОДЕЛИ ВЫГРУЖЕНЫ")
            return

        self._set_recording_controls(False)
        model_path = voice_model_path()
        if not model_path.is_file():
            audio_path.unlink(missing_ok=True)
            self._append(
                "Локальная модель речи не установлена. Нажми «Скачать модель русской речи». "
                "Распознавание выполняется на компьютере, без платного сервера."
            )
            self.overlay.show_message(
                "Не установлена локальная модель русской речи. "
                "Открой окно помощника и скачай Whisper Tiny.",
                self.monitor.value(),
            )
            return

        self.overlay.show_message("Речь записана. Распознаю вопрос…", self.monitor.value())
        self._last_audio = audio_path
        self._start_task(
            "transcribe",
            lambda: self.models.run_task(
                "transcribe",
                {"audio_path": str(audio_path), "model_path": str(model_path)},
                timeout=180,
            ),
        )

    def _set_recording_controls(self, recording: bool) -> None:
        self.send_button.setEnabled(not recording)
        self.snapshot_button.setEnabled(not recording)
        self.search_button.setEnabled(not recording)
        self.download_voice_button.setEnabled(not recording)
        self.command_input.setEnabled(not recording)
        self.monitor.setEnabled(not recording)
        self.voice_button.setEnabled(True)

    def _download_voice_model(self) -> None:
        model_path = voice_model_path()
        if model_path.is_file():
            self._append("Модель речи уже установлена: " + str(model_path))
            return
        self._append("Начинаю однократную загрузку Whisper Tiny. После загрузки модель останется на диске.")
        self._start_task("download_voice", download_voice_tiny)

    def _search(self) -> None:
        query = self.command_input.text().strip()
        if not query:
            self._append("Введи запрос в поле и нажми «Найти в интернете».")
            return
        self.command_input.clear()
        self._start_search(query)

    def _start_search(self, query: str) -> None:
        query = query.strip()
        if not query:
            self._reply("Напиши текст запроса после команды /search.")
            return
        self._append("Поиск: " + query)
        self._start_task("search", lambda: search_web(query, max_results=5))

    def _start_task(self, kind: str, task: Callable[[], Any]) -> None:
        if self._busy:
            self._append("Диспетчер занят: дождись завершения текущей задачи.")
            return
        self._busy = True
        self._set_controls_enabled(False)
        self.state_label.setText("ВЫПОЛНЯЕТСЯ: " + kind.upper())

        def run() -> None:
            try:
                result = task()
                self._signals.task_result.emit(kind, result)
            except Exception as exc:  # noqa: BLE001 - surface task failures to the UI
                self._signals.task_error.emit(f"{kind}: {exc}")

        threading.Thread(target=run, name=f"assistant-{kind}", daemon=True).start()

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.send_button.setEnabled(enabled)
        self.snapshot_button.setEnabled(enabled)
        self.search_button.setEnabled(enabled)
        self.voice_button.setEnabled(enabled)
        self.download_voice_button.setEnabled(enabled)
        self.command_input.setEnabled(enabled)
        self.monitor.setEnabled(enabled)

    def _on_task_result(self, kind: str, result: Any) -> None:
        self._busy = False
        self._set_controls_enabled(True)
        self.state_label.setText("ГОТОВ · МОДЕЛИ ВЫГРУЖЕНЫ")

        if kind == "download_voice":
            self._append("Модель русской речи сохранена на диск: " + str(result))
            return

        if kind == "ocr":
            text = str(result.get("text", "")).strip()
            peak = result.get("peak_tree_rss_mb", "—")
            limit = result.get("memory_limit_mb", "—")
            self.memory_label.setText(
                f"OCR: пик {peak} МБ из лимита {limit} МБ. Процесс модели закрыт."
            )
            self._append(f"OCR завершён. Пиковая память процесса/дерева: {peak} МБ.")
            if not text:
                self._append("Текст на снимке не распознан. Ничего не записано в профиль.")
                return
            self._append("Распознанный текст (" + str(result.get("language_model", "OCR")) + "):")
            for line in result.get("lines", [])[:80]:
                region = str(line.get("region", "экран"))
                x = float(line.get("x", 0.0)) * 100
                y = float(line.get("y", 0.0)) * 100
                confidence = float(line.get("confidence", 0.0)) * 100
                self._append(
                    f"[{region}, X {x:.0f}%, Y {y:.0f}%, уверенность {confidence:.0f}%] "
                    + str(line.get("text", ""))
                )
            answer = QMessageBox.question(
                self,
                "Подтверждение данных",
                "OCR нашёл текст на снимке. Разобрать его и сохранить однозначно "
                "распознанные сведения в профиль персонажа?\n\n" + text[:1800],
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                parsed = self.commands.process(text, source="screen_ocr")
                self._append("Результат сохранения: " + parsed.reply)
                self._refresh_profile()
            else:
                self._append("Профиль не изменён. Распознанный текст оставлен только в сообщениях.")
            return

        if kind == "transcribe":
            if self._last_audio is not None:
                self._last_audio.unlink(missing_ok=True)
                self._last_audio = None
            transcript = str(result.get("text", "")).strip()
            peak = result.get("peak_tree_rss_mb", "—")
            limit = result.get("memory_limit_mb", "—")
            self.memory_label.setText(
                f"Whisper Tiny: пик {peak} МБ из лимита {limit} МБ. Процесс модели закрыт."
            )
            self._append(
                f"Голос распознан (язык: {result.get('language', 'ru')}): "
                f"{transcript or 'речь не распознана'}"
            )
            if transcript:
                self.command_input.setText(transcript)
                self._send_command()
                self._refresh_profile()
            else:
                self.overlay.show_message("Речь не распознана. Попробуй ещё раз.", self.monitor.value())
            return

        if kind == "search":
            if not result:
                self._append("Поиск не вернул результатов.")
                return
            for index, item in enumerate(result, start=1):
                self._append(f"{index}. {item.title}\n{item.snippet}\n{item.url}")
            self._append("Результаты получены из интернета. Проверяй дату публикации и актуальность патча.")
            if self.overlay.isVisible() and result:
                first = result[0]
                self.overlay.show_message(
                    f"Результаты поиска: {first.title}\n{first.snippet}",
                    self.monitor.value(),
                )
            return

    def _on_task_error(self, message: str) -> None:
        self._busy = False
        self._set_controls_enabled(True)
        self.state_label.setText("ГОТОВ · МОДЕЛИ ВЫГРУЖЕНЫ")
        self._append("Задача не выполнена: " + message)
        if self.overlay.isVisible():
            self.overlay.show_message("Ошибка помощника:\n" + message, self.monitor.value())
        if self._last_audio is not None:
            self._last_audio.unlink(missing_ok=True)
            self._last_audio = None

    def closeEvent(self, event) -> None:
        self.hotkeys.close()
        self.quick_input.close()
        self.overlay.close()
        if self.recorder.is_recording:
            try:
                self.recorder.stop(snapshot_dir() / "discarded.wav").unlink(missing_ok=True)
            except RuntimeError:
                self._append("Не удалось корректно завершить запись с микрофона.")
        self.store.close()
        event.accept()
