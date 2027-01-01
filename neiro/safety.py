from __future__ import annotations

import ctypes
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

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


class DiskSpaceError(RuntimeError):
    """Raised before a generation job can fill the selected output drive."""


@dataclass(frozen=True)
class DiskSnapshot:
    path: Path
    free_bytes: int

    @property
    def free_gib(self) -> float:
        return self.free_bytes / GIB


def disk_snapshot(path: str | Path) -> DiskSnapshot:
    target = Path(path).expanduser().resolve()
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError as exc:
        raise DiskSpaceError(f"Не удалось проверить свободное место на диске {probe}: {exc}") from exc
    return DiskSnapshot(probe, int(usage.free))


def require_free_disk(task_name: str, path: str | Path, minimum_gib: float = 2.0) -> DiskSnapshot:
    snapshot = disk_snapshot(path)
    if snapshot.free_bytes < int(minimum_gib * GIB):
        raise DiskSpaceError(
            f"Недостаточно места для задачи «{task_name}». "
            f"На диске {snapshot.path} свободно {snapshot.free_gib:.1f} ГБ, "
            f"нужно оставить минимум {minimum_gib:.1f} ГБ. "
            "Выбери другую папку хранения на диске с большим свободным местом."
        )
    return snapshot


def run_in_memory_limited_job(
    args: list[str],
    *,
    cwd: str | Path,
    timeout: int,
    memory_limit_gib: float = 6.0,
    creationflags: int = 0,
):
    """Run a child process with a Windows Job Object process-commit limit.

    On Windows the child starts suspended, is assigned to the job, and only then
    resumes. On other platforms it runs normally; stable-diffusion.cpp's own
    --max-ram budget remains in force on all platforms.
    """
    import subprocess

    if os.name != "nt":
        return subprocess.run(
            args, cwd=cwd, text=True, capture_output=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=creationflags,
        )

    import ctypes
    from ctypes import wintypes

    class BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limit = EXTENDED_LIMIT_INFORMATION()
    limit.BasicLimitInformation.LimitFlags = 0x00000100 | 0x00002000  # PROCESS_MEMORY | KILL_ON_JOB_CLOSE
    limit.ProcessMemoryLimit = int(memory_limit_gib * GIB)
    if not kernel32.SetInformationJobObject(
        job, 9, ctypes.byref(limit), ctypes.sizeof(limit)
    ):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel32.CloseHandle(job)
        raise RuntimeError(f"Не удалось задать лимит RAM {memory_limit_gib:.1f} ГБ: {error}")

    suspended_flag = 0x00000004  # CREATE_SUSPENDED
    child = None
    try:
        child = subprocess.Popen(
            args,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags | suspended_flag,
        )
        thread_handle = getattr(child, "_thread", None)
        if not thread_handle:
            raise RuntimeError("Windows не вернула handle потока для включения RAM-лимита.")
        if not kernel32.AssignProcessToJobObject(job, child._handle):
            error = ctypes.WinError(ctypes.get_last_error())
            raise RuntimeError(f"Не удалось назначить процессу лимит RAM {memory_limit_gib:.1f} ГБ: {error}")
        if kernel32.ResumeThread(thread_handle) == 0xFFFFFFFF:
            error = ctypes.WinError(ctypes.get_last_error())
            raise RuntimeError(f"Не удалось запустить генератор после установки RAM-лимита: {error}")
        stdout, stderr = child.communicate(timeout=timeout)
        return subprocess.CompletedProcess(args, child.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        if child is not None:
            child.kill()
            child.communicate()
        raise
    except Exception:
        if child is not None and child.poll() is None:
            # Resume a suspended child before terminating it.
            thread_handle = getattr(child, "_thread", None)
            if thread_handle:
                kernel32.ResumeThread(thread_handle)
            child.kill()
            child.wait()
        raise
    finally:
        kernel32.CloseHandle(job)
