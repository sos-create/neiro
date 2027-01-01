from __future__ import annotations

import sys
import pytest

from neiro.safety import (
    GIB,
    MemorySnapshot,
    ResourceLimitError,
    DiskSpaceError,
    DiskSnapshot,
    disk_snapshot,
    require_available_memory,
    require_free_disk,
    run_in_memory_limited_job,
)


def test_memory_snapshot_available_property():
    snapshot = MemorySnapshot(total_bytes=12 * GIB, available_bytes=6 * GIB)
    assert snapshot.available_gib == 6.0


def test_resource_guard_blocks_when_free_ram_is_low(monkeypatch):
    import neiro.safety as safety
    monkeypatch.setattr(safety, "memory_snapshot", lambda: MemorySnapshot(12 * GIB, 2 * GIB))
    with pytest.raises(ResourceLimitError, match="2.0 ГБ"):
        require_available_memory("Anima", 6.0)


def test_resource_guard_allows_enough_free_ram(monkeypatch):
    import neiro.safety as safety
    expected = MemorySnapshot(12 * GIB, 7 * GIB)
    monkeypatch.setattr(safety, "memory_snapshot", lambda: expected)
    assert require_available_memory("Anima", 6.0) is expected


def test_resource_guard_fails_closed_when_memory_cannot_be_checked(monkeypatch):
    import neiro.safety as safety
    monkeypatch.setattr(safety, "memory_snapshot", lambda: None)
    with pytest.raises(ResourceLimitError, match="отменён"):
        require_available_memory("Anima", 6.0)


def test_disk_snapshot_reports_existing_workspace(tmp_path):
    result = disk_snapshot(tmp_path)
    assert result.path == tmp_path.resolve()
    assert result.free_bytes > 0
    assert result.free_gib > 0


def test_disk_guard_blocks_before_work_starts(monkeypatch, tmp_path):
    import neiro.safety as safety
    monkeypatch.setattr(safety, "disk_snapshot", lambda _path: DiskSnapshot(tmp_path, 512 * 1024**2))
    with pytest.raises(DiskSpaceError, match="Недостаточно места"):
        require_free_disk("генерация", tmp_path, 2.0)


def test_job_runner_launches_child_and_returns_output(tmp_path):
    completed = run_in_memory_limited_job(
        [sys.executable, "-c", "print('neiro-job-ok')"],
        cwd=tmp_path,
        timeout=30,
        memory_limit_gib=1.0,
    )
    assert completed.returncode == 0
    assert "neiro-job-ok" in completed.stdout


def test_anima_process_budget_is_exactly_six_gib():
    from neiro.image_tools import IMAGE_PROCESS_RAM_LIMIT_GIB
    assert IMAGE_PROCESS_RAM_LIMIT_GIB == 6.0
