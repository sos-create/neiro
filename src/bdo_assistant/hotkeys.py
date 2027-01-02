from __future__ import annotations

import ctypes
import json
import sys
from dataclasses import dataclass
from typing import Callable, Iterable

from PySide6.QtCore import QAbstractNativeEventFilter

from .paths import app_data_dir


@dataclass(frozen=True)
class Hotkey:
    name: str
    label: str
    virtual_key: int


MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

HOTKEY_NAMES = ("show_input", "toggle_voice", "toggle_overlay", "hide_overlay")
HOTKEY_TITLES = {
    "show_input": "Открыть поле вопроса",
    "toggle_voice": "Начать / остановить запись голоса",
    "toggle_overlay": "Показать / скрыть ответы",
    "hide_overlay": "Полностью скрыть панель",
}
DEFAULT_HOTKEYS = (
    Hotkey("show_input", "Ctrl+Shift+Q", ord("Q")),
    Hotkey("toggle_voice", "Ctrl+Shift+V", ord("V")),
    Hotkey("toggle_overlay", "Ctrl+Shift+O", ord("O")),
    Hotkey("hide_overlay", "Ctrl+Shift+H", ord("H")),
)


def parse_hotkey_sequence(name: str, sequence: str) -> Hotkey:
    """Accept only a single Ctrl+Shift+letter/digit chord, never Alt or game F-keys."""
    if name not in HOTKEY_TITLES:
        raise ValueError("Неизвестное действие горячей клавиши.")

    parts = [part.strip() for part in str(sequence).split("+") if part.strip()]
    if len(parts) != 3:
        raise ValueError(
            "Нужно одно сочетание вида Ctrl+Shift+Q: две клавиши-модификатора и одна буква или цифра."
        )

    modifiers = {part.casefold() for part in parts[:2]}
    if modifiers != {"ctrl", "shift"}:
        raise ValueError(
            "Для защиты от случайных игровых действий разрешены только Ctrl+Shift и одна буква или цифра. Alt и Win не используются."
        )

    key = parts[2].upper()
    if len(key) != 1 or not key.isascii() or not key.isalnum():
        raise ValueError("Последняя клавиша должна быть одной латинской буквой A–Z или цифрой 0–9.")

    return Hotkey(name, f"Ctrl+Shift+{key}", ord(key))


def validate_hotkeys(hotkeys: Iterable[Hotkey]) -> tuple[Hotkey, ...]:
    items = tuple(hotkeys)
    by_name = {item.name: item for item in items}
    if len(by_name) != len(items) or set(by_name) != set(HOTKEY_NAMES):
        raise ValueError("Нужно назначить все четыре действия, без повторяющихся имён.")
    if len({item.virtual_key for item in items}) != len(items):
        raise ValueError("Два действия не могут использовать одно и то же сочетание.")
    normalized = []
    for name in HOTKEY_NAMES:
        item = by_name[name]
        parsed = parse_hotkey_sequence(name, item.label)
        if parsed.virtual_key != item.virtual_key or parsed.label != item.label:
            raise ValueError("Некорректное сочетание клавиш: " + item.label)
        normalized.append(parsed)
    return tuple(normalized)


def load_hotkey_settings() -> tuple[Hotkey, ...]:
    """Load user choices; invalid or missing settings safely fall back to defaults."""
    path = app_data_dir() / "hotkeys.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return DEFAULT_HOTKEYS
        items = tuple(
            parse_hotkey_sequence(name, str(raw.get(name, default.label)))
            for name, default in zip(HOTKEY_NAMES, DEFAULT_HOTKEYS)
        )
        return validate_hotkeys(items)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return DEFAULT_HOTKEYS


def save_hotkey_settings(hotkeys: Iterable[Hotkey]) -> None:
    items = validate_hotkeys(hotkeys)
    path = app_data_dir() / "hotkeys.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps({item.name: item.label for item in items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


class _HotkeyMessage(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("w_param", ctypes.c_size_t),
    ]


class GlobalHotkeys(QAbstractNativeEventFilter):
    """Registers explicit Windows shortcuts; it does not read or synthesize game input."""

    def __init__(
        self,
        handlers: dict[str, Callable[[], None]],
        hotkeys: Iterable[Hotkey] = DEFAULT_HOTKEYS,
    ) -> None:
        super().__init__()
        self._handlers = handlers
        self._hotkeys = validate_hotkeys(hotkeys)
        self._registered_hotkeys: dict[int, Hotkey] = {}
        self._app = None
        self._user32 = None
        self._filter_installed = False
        self.status: list[str] = []

    @property
    def hotkeys(self) -> tuple[Hotkey, ...]:
        return self._hotkeys

    def install(self, app) -> list[str]:
        if self._user32 is not None or self._filter_installed:
            self.close()
        self.status = []
        if sys.platform != "win32":
            self.status = ["Глобальные клавиши доступны только в Windows 10/11."]
            return list(self.status)

        self._app = app
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.RegisterHotKey.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        self._user32.RegisterHotKey.restype = ctypes.c_int
        self._user32.UnregisterHotKey.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._user32.UnregisterHotKey.restype = ctypes.c_int

        modifiers = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT
        for hotkey_id, hotkey in enumerate(self._hotkeys, start=1):
            handler = self._handlers.get(hotkey.name)
            if handler is None:
                continue
            registered = self._user32.RegisterHotKey(
                None,
                hotkey_id,
                modifiers,
                hotkey.virtual_key,
            )
            if registered:
                self._registered_hotkeys[hotkey_id] = hotkey
                self.status.append(f"{hotkey.label} — {hotkey.name}")
            else:
                error_code = ctypes.get_last_error()
                self.status.append(
                    f"{hotkey.label} — не зарегистрировано (код Windows {error_code})"
                )

        if self._registered_hotkeys:
            app.installNativeEventFilter(self)
            self._filter_installed = True
        if not self.status:
            self.status.append("Глобальные клавиши не зарегистрированы.")
        return list(self.status)

    def reconfigure(self, app, hotkeys: Iterable[Hotkey]) -> list[str]:
        """Replace shortcuts immediately and register the new set without restarting."""
        self.close()
        self._hotkeys = validate_hotkeys(hotkeys)
        return self.install(app)

    def nativeEventFilter(self, event_type, message) -> tuple[bool, int]:
        try:
            event_name = bytes(event_type)
        except (TypeError, ValueError):
            event_name = str(event_type).encode("ascii", errors="ignore")
        if event_name not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0

        try:
            native_message = ctypes.cast(
                int(message),
                ctypes.POINTER(_HotkeyMessage),
            ).contents
        except (TypeError, ValueError, OSError):
            return False, 0

        if native_message.message != WM_HOTKEY:
            return False, 0

        hotkey = self._registered_hotkeys.get(int(native_message.w_param))
        if hotkey is None:
            return False, 0

        handler = self._handlers.get(hotkey.name)
        if handler is None:
            return False, 0

        handler()
        return True, 0

    def close(self) -> None:
        if self._user32 is not None:
            for hotkey_id in self._registered_hotkeys:
                self._user32.UnregisterHotKey(None, hotkey_id)
        if self._app is not None and self._filter_installed:
            self._app.removeNativeEventFilter(self)
        self._registered_hotkeys.clear()
        self._filter_installed = False
        self._app = None
        self._user32 = None
