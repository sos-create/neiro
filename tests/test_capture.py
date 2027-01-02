from pathlib import Path

from PIL import Image

from bdo_assistant.capture import capture_single_frame


class FakeShot:
    size = (1920, 1080)

    def __init__(self) -> None:
        self.rgb = bytes([12, 24, 36]) * (self.size[0] * self.size[1])


class FakeMss:
    monitors = [
        {"left": 0, "top": 0, "width": 3000, "height": 1200},
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
    ]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def grab(self, _monitor):
        return FakeShot()


def test_single_snapshot_is_downscaled_and_keeps_aspect(monkeypatch, tmp_path: Path) -> None:
    import bdo_assistant.capture as capture_module

    monkeypatch.setattr(capture_module.mss, "mss", FakeMss)
    destination = tmp_path / "snapshot.png"

    info = capture_single_frame(0, destination)

    assert destination.is_file()
    image = Image.open(destination)
    assert image.size == (1280, 720)
    assert info.source_width == 1920
    assert info.output_height == 720


def test_snapshot_rejects_missing_monitor(tmp_path: Path, monkeypatch) -> None:
    import pytest
    import bdo_assistant.capture as capture_module

    monkeypatch.setattr(capture_module.mss, "mss", FakeMss)
    with pytest.raises(ValueError, match="Monitor"):
        capture_single_frame(2, tmp_path / "missing.png")
