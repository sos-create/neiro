import pytest

from bdo_assistant.models import ModelManager


def test_model_manager_rejects_unknown_task() -> None:
    manager = ModelManager()
    with pytest.raises(ValueError, match="Unsupported"):
        manager.run_task("image-generation", {})


def test_model_manager_rejects_too_small_memory_limit() -> None:
    with pytest.raises(ValueError, match="at least 256"):
        ModelManager(memory_limit_mb=128)


def test_model_manager_starts_idle() -> None:
    assert ModelManager().is_busy is False
