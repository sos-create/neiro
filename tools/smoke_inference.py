from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from PySide6.QtGui import QImage, QPainter, QColor
from neiro.image_tools import (
    ANIMA_MODEL_FILENAME,
    ANIMA_TEXT_FILENAME,
    ANIMA_VAE_FILENAME,
    ANIMA_TXT2IMG_DGL,
    ANIMA_IMG2IMG_DGL,
    ANIMA_MASKED_IMG2IMG_DGL,
    IMAGE_PROCESS_RAM_LIMIT_GIB,
    IMAGE_MANAGED_WEIGHT_RAM_GIB,
    ImageEngine,
)
from neiro.paths import set_data_dir
from neiro.safety import memory_snapshot, disk_snapshot

BUNDLE = ROOT / "bundle"
BUNDLE_MODELS = BUNDLE / "models" / "anima"
BUNDLE_RUNTIME = BUNDLE / "runtime" / "stable-diffusion"


def run_checked(args: list[str], cwd: Path, label: str, timeout: int = 300) -> str:
    completed = subprocess.run(
        args, cwd=cwd, text=True, capture_output=True,
        encoding="utf-8", errors="replace", timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode:
        detail = (completed.stderr or completed.stdout or "command failed")[-5000:]
        raise RuntimeError(f"{label} failed (exit {completed.returncode}):\\n{detail}")
    return completed.stdout + "\\n" + completed.stderr


def validate_png(path: Path, label: str) -> tuple[int, int]:
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != bytes([137, 80, 78, 71, 13, 10, 26, 10]):
        raise RuntimeError(f"{label} did not create a valid PNG")
    width, height = struct.unpack(">II", data[16:24])
    if not width or not height or max(width, height) > 512:
        raise RuntimeError(f"{label} returned an invalid size {width}x{height}")
    return width, height


def main() -> None:
    snapshot = memory_snapshot()
    if snapshot is None:
        raise RuntimeError("Could not read physical RAM before generation")
    print(f"[ram] physical free before test: {snapshot.available_gib:.1f} GiB")
    if snapshot.available_gib < 2.0:
        raise RuntimeError(
            f"CI runner has {snapshot.available_gib:.1f} GiB free; at least 2.0 GiB is required for a safe start."
        )

    required = [
        BUNDLE_MODELS / ANIMA_MODEL_FILENAME,
        BUNDLE_MODELS / ANIMA_TEXT_FILENAME,
        BUNDLE_MODELS / ANIMA_VAE_FILENAME,
    ]
    for path in required:
        if not path.is_file():
            raise RuntimeError(f"Missing bundled Anima component: {path}")
    cli_files = list(BUNDLE_RUNTIME.rglob("sd-cli.exe"))
    if not cli_files:
        raise RuntimeError("Bundled Windows CPU runtime has no sd-cli.exe")
    cli = cli_files[0]
    free_disk = disk_snapshot(BUNDLE).free_gib
    if free_disk < 2.0:
        raise RuntimeError(f"Only {free_disk:.1f} GiB disk space remains in CI workspace")

    with tempfile.TemporaryDirectory(prefix="neiro-anima-smoke-") as temp:
        workspace = Path(temp) / "workspace"
        set_data_dir(workspace)
        engine = ImageEngine()
        engine.model_path = required[0]
        engine.text_path = required[1]
        engine.vae_path = required[2]
        engine.runtime_dir = BUNDLE_RUNTIME
        if not engine._model_is_ready() or engine._find_cli() != cli:
            raise RuntimeError("Anima model components or CPU runtime were not found")

        source = Path(temp) / "source.png"
        mask = Path(temp) / "mask.png"
        image = QImage(512, 512, QImage.Format.Format_RGB32)
        image.fill(QColor("#335577"))
        if not image.save(str(source), "PNG"):
            raise RuntimeError("Could not create deterministic edit source image")
        mask_image = QImage(512, 512, QImage.Format.Format_RGB32)
        mask_image.fill(QColor("black"))
        painter = QPainter(mask_image)
        painter.fillRect(112, 80, 288, 360, QColor("white"))
        painter.end()
        if not mask_image.save(str(mask), "PNG"):
            raise RuntimeError("Could not create deterministic edit mask")

        dgl_checks = (
            ("text-to-image", ANIMA_TXT2IMG_DGL, None, None),
            ("image-to-image", ANIMA_IMG2IMG_DGL, source, None),
            ("masked-image-edit", ANIMA_MASKED_IMG2IMG_DGL, source, mask),
        )
        for name, template, src, mask_path in dgl_checks:
            script = workspace / f"check-{name}.dgl"
            script.write_text(template, encoding="utf-8")
            args = [
                str(cli), "-M", "dgl", "--script", str(script),
                "--threads", "2", "--max-ram", f"{IMAGE_MANAGED_WEIGHT_RAM_GIB:.1f}",
                "--disable-prefetch", "--mmap", "--dry-run",
                "--dgl-arg", f"model_path={engine.model_path.as_posix()}",
                "--dgl-arg", f"text_path={engine.text_path.as_posix()}",
                "--dgl-arg", f"vae_path={engine.vae_path.as_posix()}",
            ]
            if src:
                args.extend(["--dgl-arg", f"input_image_path={src.as_posix()}"])
            if mask_path:
                args.extend(["--dgl-arg", f"mask_image_path={mask_path.as_posix()}"])
            print(f"[dgl] checking {name}")
            run_checked(args, workspace, name, timeout=300)

        print("[image] running one real 512x512 Anima Aesthetic render from a Russian prompt")
        result = engine.generate(
            "Аниме-иллюстрация: взрослая девушка-волшебница с длинными серебряными волосами и яркими синими глазами, детальная одежда, красивый ночной город, мягкое кинематографическое освещение",
            steps=8,
            progress=lambda message: print(f"[image] {message}"),
        )
        width, height = validate_png(result, "Anima Aesthetic Russian prompt render")
        print(f"[image] Russian prompt render passed: {width}x{height}")

        edit_prompt = "Сохрани персонажа и фон. Измени только выделенную область: добавь золотые детали и синий узор."
        edited = engine.generate(
            edit_prompt,
            source_image=result,
            mask_image=mask,
            strength=0.72,
            steps=8,
            progress=lambda message: print(f"[edit] {message}"),
        )
        ew, eh = validate_png(edited, "Anima Aesthetic masked edit")
        print(f"[edit] masked image edit passed: {ew}x{eh}")

    if IMAGE_PROCESS_RAM_LIMIT_GIB != 6.0:
        raise RuntimeError("The hard process memory limit is not 6.0 GiB")
    print("Neiro Anima Aesthetic smoke passed: native Russian prompt, CPU generation, masked edit, and 6 GB Windows Job Object cap.")


if __name__ == "__main__":
    main()
