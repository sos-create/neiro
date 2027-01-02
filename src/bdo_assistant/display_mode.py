from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import PureWindowsPath


WS_CAPTION = 0x00C00000
WS_MAXIMIZE = 0x01000000
_BDO_EXECUTABLES = {"blackdesert.exe", "blackdesert64.exe", "bdo.exe", "bdo64.exe"}


@dataclass(frozen=True)
class DisplayModeInfo:
    label: str
    report: str
    window_title: str = ""


def is_bdo_game_window(title: str, process_name: str) -> bool:
    """Match the public window title or executable name without reading game memory."""
    normalized_title = " ".join(title.casefold().replace("_", " ").split())
    executable = PureWindowsPath(process_name).name.casefold()
    if executable in _BDO_EXECUTABLES:
        return True
    if executable in {"chrome.exe", "msedge.exe", "firefox.exe", "opera.exe", "brave.exe", "browser.exe"}:
        return False
    if "launcher" in executable or "launcher" in normalized_title:
        return False
    return "black desert" in normalized_title or "blackdesert" in normalized_title


def classify_window_geometry(
    rect: tuple[int, int, int, int],
    monitor: tuple[int, int, int, int],
    style: int,
) -> str:
    """Classify observable window geometry; never claims to identify exclusive fullscreen."""
    left, top, right, bottom = rect
    mon_left, mon_top, mon_right, mon_bottom = monitor
    tolerance = 3
    fills_monitor = (
        abs(left - mon_left) <= tolerance
        and abs(top - mon_top) <= tolerance
        and abs(right - mon_right) <= tolerance
        and abs(bottom - mon_bottom) <= tolerance
    )
    if fills_monitor and not (style & WS_CAPTION):
        return "fullscreen_sized"
    if style & WS_MAXIMIZE:
        return "maximized"
    return "windowed"


def detect_display_mode() -> DisplayModeInfo:
    """Inspect only the BDO top-level window using public Win32 APIs and process metadata."""
    if sys.platform != "win32":
        return DisplayModeInfo(
            "Недоступно",
            "Определение режима окна доступно только в Windows 10/11.",
        )

    import ctypes
    from ctypes import wintypes

    import psutil

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    current_pid = os.getpid()
    candidates: list[
        tuple[
            int,
            str,
            str,
            tuple[int, int, int, int],
            tuple[int, int, int, int],
            int,
        ]
    ] = []

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    get_window_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)

    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HANDLE
    user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MONITORINFO)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    get_window_long.argtypes = [wintypes.HWND, ctypes.c_int]
    get_window_long.restype = ctypes.c_ssize_t
    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL

    def enum_callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True

        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value or pid.value == current_pid:
            return True

        class_buffer = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, class_buffer, len(class_buffer))
        if class_buffer.value in {"Shell_TrayWnd", "Progman", "WorkerW"}:
            return True

        try:
            process_name = psutil.Process(int(pid.value)).name()
        except (psutil.Error, OSError):
            process_name = ""

        title_buffer = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
        title = title_buffer.value or process_name or class_buffer.value
        if not is_bdo_game_window(title, process_name):
            return True

        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width <= 0 or height <= 0:
            return True

        monitor_handle = user32.MonitorFromWindow(hwnd, 2)
        monitor_info = MONITORINFO()
        monitor_info.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(monitor_handle, ctypes.byref(monitor_info)):
            return True

        monitor_rect = monitor_info.rcMonitor
        monitor_width = monitor_rect.right - monitor_rect.left
        monitor_height = monitor_rect.bottom - monitor_rect.top
        if width < monitor_width * 0.20 or height < monitor_height * 0.20:
            return True

        style = int(get_window_long(hwnd, -16))
        area = width * height
        candidates.append(
            (
                area,
                title,
                process_name,
                (rect.left, rect.top, rect.right, rect.bottom),
                (
                    monitor_rect.left,
                    monitor_rect.top,
                    monitor_rect.right,
                    monitor_rect.bottom,
                ),
                style,
            )
        )
        return True

    callback = enum_proc(enum_callback)
    user32.EnumWindows(callback, 0)
    if not candidates:
        return DisplayModeInfo(
            "Игра не найдена",
            "Не удалось достоверно найти окно Black Desert Online по имени процесса или "
            "заголовку. Проверка не будет подменять его браузером или другим большим окном. "
            "Убедись, что игра запущена, и повтори проверку.",
        )

    _, title, process_name, rect, monitor, style = max(
        candidates, key=lambda item: item[0]
    )
    mode = classify_window_geometry(rect, monitor, style)
    process_label = f" ({process_name})" if process_name else ""
    if mode == "fullscreen_sized":
        return DisplayModeInfo(
            "На весь монитор",
            f"Окно Black Desert «{title}»{process_label} занимает весь монитор без заголовка. "
            "Это соответствует геометрии Borderless (безрамочный режим), но внешняя проверка "
            "Windows не может надёжно отличить его от эксклюзивного Fullscreen. "
            "Оверлей обычно отображается в Borderless; эксклюзивный Fullscreen может его скрывать.",
            title,
        )
    if mode == "maximized":
        return DisplayModeInfo(
            "Оконный режим · развернуто",
            f"Окно Black Desert «{title}»{process_label} развёрнуто на рабочую область Windows, "
            "но сохраняет оконный стиль. Оверлей поверх обычно может отображаться.",
            title,
        )
    return DisplayModeInfo(
        "Оконный режим",
        f"Найдено обычное окно Black Desert «{title}»{process_label}. "
        "Оверлей поверх обычно может отображаться; эксклюзивный полноэкранный режим "
        "может скрыть внешнюю панель.",
        title,
    )
