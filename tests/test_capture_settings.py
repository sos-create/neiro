import pytest

from bdo_companion.capture import CaptureSettings


def test_default_capture_settings_are_30_fps_auto() -> None:
    settings = CaptureSettings()

    assert settings.fps == 30
    assert settings.monitor_index == 0
    assert settings.backend == "auto"


@pytest.mark.parametrize("fps", [0, -1, 61, 120])
def test_capture_settings_reject_invalid_fps(fps: int) -> None:
    with pytest.raises(ValueError, match="fps"):
        CaptureSettings(fps=fps)


@pytest.mark.parametrize("monitor_index", [-1, 16])
def test_capture_settings_reject_invalid_monitor(monitor_index: int) -> None:
    with pytest.raises(ValueError, match="monitor_index"):
        CaptureSettings(monitor_index=monitor_index)


def test_capture_settings_reject_unknown_backend() -> None:
    with pytest.raises(ValueError, match="backend"):
        CaptureSettings(backend="injected")
