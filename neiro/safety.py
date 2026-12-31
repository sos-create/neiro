from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

GIB = 1024 ** 3


@dataclass(frozen=True)
class MemorySnapshot:
    total_bytes: int
    available_bytes: int

    @property
    def available_gib(self) -> float:
        return self.available_bytes / GIB


class ResourceLimitError(RuntimeError):
    """Raised when a model would likely exhaust physical memory."""


def memory_snapshot() -> MemorySnapshot | None:
    """Return physical RAM totals using only the standard library."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            query = kernel32.GlobalMemoryStatusEx
            query.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
            query.restype = ctypes.c_int
            if query(ctypes.byref(status)):
                return MemorySnapshot(int(status.ullTotalPhys), int(status.ullAvailPhys))
        except (AttributeError, OSError):
            return None
        return None

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        return MemorySnapshot(total_pages * page_size, available_pages * page_size)
    except (AttributeError, OSError, ValueError):
        return None


def require_available_memory(task_name: str, minimum_gib: float) -> MemorySnapshot:
    snapshot = memory_snapshot()
    if snapshot is None:
        raise ResourceLimitError(
            f"Neiro не смогла проверить свободную оперативную память перед задачей «{task_name}». "
            "Запуск отменён для защиты компьютера."
        )
    required = int(minimum_gib * GIB)
    if snapshot.available_bytes < required:
        free = snapshot.available_gib
        raise ResourceLimitError(
            f"Недостаточно свободной RAM для задачи «{task_name}»: сейчас {free:.1f} ГБ, "
            f"нужно не менее {minimum_gib:.1f} ГБ. Закрой тяжёлые программы и повтори запуск."
        )
    return snapshot


def low_priority_creation_flags() -> int:
    """Run model processes below normal priority on Windows."""
    if os.name != "nt":
        return 0
    return (
        getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0)
        | getattr(__import__("subprocess"), "BELOW_NORMAL_PRIORITY_CLASS", 0)
    )
