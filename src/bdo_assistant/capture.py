from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mss
from PIL import Image


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    source_width: int
    source_height: int
    output_width: int
    output_height: int


def capture_single_frame(
    monitor_index: int,
    output_path: str | Path,
    max_width: int = 1280,
    max_height: int = 720,
) -> SnapshotInfo:
    """Capture one user-requested monitor frame and downscale it without distortion."""
    if monitor_index < 0:
        raise ValueError("monitor_index must be zero or greater")
    if max_width < 160 or max_height < 120:
        raise ValueError("Maximum image dimensions are too small")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with mss.mss() as capture:
        monitors = capture.monitors[1:]
        if monitor_index >= len(monitors):
            raise ValueError(
                f"Monitor {monitor_index + 1} not found; available monitors: {len(monitors)}"
            )
        shot = capture.grab(monitors[monitor_index])
        source_width, source_height = shot.size
        image = Image.frombytes("RGB", shot.size, shot.rgb)
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        image.save(destination, format="PNG", optimize=True)

    return SnapshotInfo(
        path=destination,
        source_width=source_width,
        source_height=source_height,
        output_width=image.width,
        output_height=image.height,
    )
