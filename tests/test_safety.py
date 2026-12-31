from neiro.safety import GIB, MemorySnapshot, ResourceLimitError, require_available_memory


def test_memory_snapshot_available_property():
    snapshot = MemorySnapshot(total_bytes=12 * GIB, available_bytes=6 * GIB)
    assert snapshot.available_gib == 6.0


def test_resource_guard_blocks_when_free_ram_is_low(monkeypatch):
    import neiro.safety as safety

    monkeypatch.setattr(safety, "memory_snapshot", lambda: MemorySnapshot(12 * GIB, 2 * GIB))
    try:
        require_available_memory("генерация изображений", 4.0)
    except ResourceLimitError as exc:
        assert "2.0 ГБ" in str(exc)
        assert "4.0 ГБ" in str(exc)
    else:
        raise AssertionError("Low-memory generation must be blocked")


def test_resource_guard_allows_enough_free_ram(monkeypatch):
    import neiro.safety as safety

    expected = MemorySnapshot(12 * GIB, 6 * GIB)
    monkeypatch.setattr(safety, "memory_snapshot", lambda: expected)
    assert require_available_memory("чат", 2.5) is expected


def test_resource_guard_fails_closed_when_memory_cannot_be_checked(monkeypatch):
    import neiro.safety as safety

    monkeypatch.setattr(safety, "memory_snapshot", lambda: None)
    try:
        require_available_memory("генерация", 4.0)
    except ResourceLimitError as exc:
        assert "отменён" in str(exc)
    else:
        raise AssertionError("Unknown memory state must not start a heavy model")



def test_text_model_refuses_to_start_under_ram_limit(tmp_path, monkeypatch):
    import pytest
    import neiro.engines as engines
    from neiro.safety import ResourceLimitError

    model = tmp_path / "small.gguf"
    model.write_bytes(b"model")
    server = tmp_path / "llama-server.exe"
    server.write_bytes(b"server")
    llm = engines.LocalLLM()
    llm.model_path = model
    monkeypatch.setattr(llm, "_find_server", lambda: server)
    monkeypatch.setattr(
        engines, "require_available_memory",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ResourceLimitError("RAM limit")),
    )
    monkeypatch.setattr(
        engines.subprocess, "Popen",
        lambda *_args, **_kwargs: pytest.fail("llama-server must not start"),
    )
    with pytest.raises(ResourceLimitError, match="RAM limit"):
        llm.start()
