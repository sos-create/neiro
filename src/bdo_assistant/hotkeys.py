from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter


@dataclass(frozen=True)
class Hotkey:
    name: str
    label: str
    virtual_key: int


MOD_ALT = 0x0001  # Reserved for conflict checks; intentionally not registered.
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

DEFAULT_HOTKEYS = (
    Hotkey("show_input", "Ctrl+Shift+F11", 0x7A),
    Hotkey("toggle_voice", "Ctrl+Shift+F12", 0x7B),
    Hotkey("toggle_overlay", "Ctrl+Shift+Insert", 0x2D),
    Hotkey("hide_overlay", "Ctrl+Shift+Home", 0x24),
)


class _HotkeyMessage(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("w_param", ctypes.c_size_t),
    ]


class GlobalHotkeys(QAbstractNativeEventFilter):
    """Registers explicit Windows shortcuts; it does not read or synthesize game input."""

    def __init__(self, handlers: dict[str, Callable[[], None]]) -> None:
        super().__init__()
        self._handlers = handlers
        self._registered_ids: list[int] = []
        self._app = None
        self._user32 = None
        self.status: list[str] = []

    def install(self, app) -> list[str]:
        if sys.platform != "win32":
            self.status = ["Глобальные клавиши доступны только в Windows 10/11."]
            return self.status

        self._app = app
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.RegisterHotKey.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        self._user32.RegisterHotKey.restype = ctypes.c_int

        modifiers = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT
        for hotkey_id, hotkey in enumerate(DEFAULT_HOTKEYS, start=1):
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
                self._registered_ids.append(hotkey_id)
                self.status.append(f"{hotkey.label} — {hotkey.name}")
            else:
                error_code = ctypes.get_last_error()
                self.status.append(
                    f"{hotkey.label} — не зарегистрировано (код Windows {error_code})"
                )

        if self._registered_ids:
            app.installNativeEventFilter(self)
        if not self.status:
            self.status.append("Глобальные клавиши не зарегистрированы.")
        return list(self.status)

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

        hotkey_index = int(native_message.w_param) - 1
        if not 0 <= hotkey_index < len(DEFAULT_HOTKEYS):
            return False, 0

        hotkey = DEFAULT_HOTKEYS[hotkey_index]
        handler = self._handlers.get(hotkey.name)
        if handler is None or hotkey_index + 1 not in self._registered_ids:
            return False, 0

        handler()
        return True, 0

    def close(self) -> None:
        if self._user32 is not None:
            for hotkey_id in self._registered_ids:
                self._user32.UnregisterHotKey(None, hotkey_id)
        if self._app is not None and self._registered_ids:
            self._app.removeNativeEventFilter(self)
        self._registered_ids.clear()
        self._app = None
        self._user32 = None
