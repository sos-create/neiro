from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from neiro.image_tools import (
    ANIMA_MODEL_DIR,
    ANIMA_MODEL_FILENAME,
    ANIMA_MODEL_URL,
    ANIMA_MODEL_SHA256,
    ANIMA_TEXT_FILENAME,
    ANIMA_TEXT_URL,
    ANIMA_TEXT_SHA256,
    ANIMA_TEXT_BYTES,
    ANIMA_VAE_FILENAME,
    ANIMA_VAE_URL,
    ANIMA_VAE_SHA256,
    ANIMA_VAE_BYTES,
    SD_URL,
    SD_SHA256,
    SD_RELEASE,
)
from neiro.engines import _download, _safe_extract
from neiro.safety import disk_snapshot, GIB

BUNDLE = ROOT / "bundle"
MODELS = BUNDLE / "models" / "anima"
RUNTIME = BUNDLE / "runtime" / "stable-diffusion"

MODEL_FILES = (
    (ANIMA_MODEL_FILENAME, ANIMA_MODEL_URL, ANIMA_MODEL_SHA256, 1_000_000_000),
    (ANIMA_TEXT_FILENAME, ANIMA_TEXT_URL, ANIMA_TEXT_SHA256, ANIMA_TEXT_BYTES),
    (ANIMA_VAE_FILENAME, ANIMA_VAE_URL, ANIMA_VAE_SHA256, ANIMA_VAE_BYTES),
)


def fetch_file(name: str, url: str, sha: str, minimum_bytes: int) -> Path:
    destination = MODELS / name
    if destination.exists() and destination.stat().st_size < minimum_bytes:
        destination.unlink()
    if not destination.is_file():
        print(f"Downloading Anima component: {name}")
        _download(url, destination, sha, lambda message: print(f"  {message}"))
    if not destination.is_file() or destination.stat().st_size < minimum_bytes:
        raise RuntimeError(f"Anima component is incomplete or too small: {name}")
    return destination


def prepare_runtime() -> None:
    executable = list(RUNTIME.rglob("sd-cli.exe")) if RUNTIME.exists() else []
    if executable:
        print(f"stable-diffusion.cpp {SD_RELEASE}: already prepared")
        return
    archive = BUNDLE / "stable-diffusion-cpu.zip"
    staging = BUNDLE / "stable-diffusion-extract"
    print(f"Downloading stable-diffusion.cpp {SD_RELEASE} Windows CPU runtime…")
    _download(SD_URL, archive, SD_SHA256, lambda message: print(f"  {message}"))
    shutil.rmtree(staging, ignore_errors=True)
    _safe_extract(archive, staging)
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.parent.mkdir(parents=True, exist_ok=True)
    source = staging
    nested = list(staging.rglob("sd-cli.exe"))
    if not nested:
        raise RuntimeError("sd-cli.exe is absent from the Windows CPU runtime archive")
    binary_dir = nested[0].parent
    if binary_dir != staging:
        source = binary_dir
    shutil.copytree(source, RUNTIME, dirs_exist_ok=True)
    archive.unlink(missing_ok=True)
    shutil.rmtree(staging, ignore_errors=True)
    if not list(RUNTIME.rglob("sd-cli.exe")):
        raise RuntimeError("Failed to prepare sd-cli.exe")


def main() -> None:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    free = disk_snapshot(ROOT).free_gib
    if free < 8.0:
        raise RuntimeError(
            f"CI workspace has only {free:.1f} GiB free; 8 GiB is required to build the installer safely."
        )
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, url, sha, minimum_bytes in MODEL_FILES:
        fetch_file(name, url, sha, minimum_bytes)
    prepare_runtime()

    required = [MODELS / item[0] for item in MODEL_FILES]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Missing Anima components: " + ", ".join(missing))

    metadata = BUNDLE / "MODEL_SOURCES.txt"
    metadata.write_text(
        "Neiro image engine: Anima Turbo v1.2 Q4_K (single native Russian-prompt generator)\\n"
        f"Diffusion model: {ANIMA_MODEL_URL}\\n"
        f"Diffusion SHA256: {ANIMA_MODEL_SHA256}\\n"
        f"Text encoder: {ANIMA_TEXT_URL}\\n"
        f"Text encoder SHA256: {ANIMA_TEXT_SHA256}\\n"
        f"VAE: {ANIMA_VAE_URL}\\n"
        f"VAE SHA256: {ANIMA_VAE_SHA256}\\n"
        f"CPU runtime: {SD_URL}\\n"
        f"CPU runtime SHA256: {SD_SHA256}\\n"
        "The Anima model is licensed under CircleStone Labs Non-Commercial License v1.2.\\n",
        encoding="utf-8",
    )
    total = sum(path.stat().st_size for path in BUNDLE.rglob("*") if path.is_file())
    print(f"Anima bundle ready: {total / GIB:.2f} GiB")
    print("Bundled: Anima Turbo v1.2 Q4_K + native Qwen3-0.6B encoder + Qwen Image VAE + Windows CPU runtime.")
    print("No separate translator, chat model, SCHP, or ControlNet is included.")


if __name__ == "__main__":
    main()
