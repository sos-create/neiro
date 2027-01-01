from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neiro.engines import (
    LLAMA_SHA256,
    LLAMA_URL,
    MODEL_FILENAME,
    MODEL_SHA256,
    MODEL_URL,
    _download,
    _safe_extract,
)
from neiro.image_tools import (
    SD_MODEL_NAME,
    SD_MODEL_REPO,
    SD_MODEL_FILENAME,
    SD_MODEL_URL,
    SD_MODEL_SHA256,
    SD_MODEL_DIRNAME,
    SD_SHA256,
    SD_URL,
)
from neiro.pose import (
    CONTROLNET_MODEL_FILENAME,
    CONTROLNET_MODEL_SHA256,
    CONTROLNET_MODEL_URL,
)


BUNDLE = ROOT / "bundle"
MODELS = BUNDLE / "models"
RUNTIME = BUNDLE / "runtime"


def extract_runtime(url: str, sha256: str, folder: str, executable: str) -> None:
    target = RUNTIME / folder
    if target.exists() and any(target.rglob(executable)):
        print(f"{folder}: already prepared")
        return
    archive = BUNDLE / f"{folder}.zip"
    staging = BUNDLE / f"{folder}-extract"
    print(f"Downloading {folder} CPU runtime...")
    _download(url, archive, sha256)
    shutil.rmtree(staging, ignore_errors=True)
    _safe_extract(archive, staging)
    shutil.rmtree(target, ignore_errors=True)
    staging.replace(target)
    archive.unlink(missing_ok=True)
    if not any(target.rglob(executable)):
        raise RuntimeError(f"{executable} was not found in {folder} archive")


def main() -> None:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    # Keep exactly one Hassaku image checkpoint and remove legacy DreamShaper assets.
    shutil.rmtree(MODELS / "sd15-uncensored-photoreal", ignore_errors=True)
    shutil.rmtree(MODELS / "dreamshaper-8", ignore_errors=True)
    shutil.rmtree(MODELS / "meinamix-meina-v11", ignore_errors=True)
    shutil.rmtree(MODELS / "loras", ignore_errors=True)
    (MODELS / "checkpoints" / "DreamShaper_8_pruned.safetensors").unlink(missing_ok=True)
    image_checkpoint = MODELS / "checkpoints" / SD_MODEL_FILENAME
    image_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not image_checkpoint.is_file():
        print(f"Downloading {SD_MODEL_NAME} from {SD_MODEL_REPO}...")
        _download(SD_MODEL_URL, image_checkpoint, SD_MODEL_SHA256)
    if not image_checkpoint.is_file():
        raise RuntimeError("Hassaku v1.2 checkpoint is missing")
    if image_checkpoint.stat().st_size < 2_000_000_000:
        raise RuntimeError("Hassaku v1.2 checkpoint is unexpectedly small")

    text_model = MODELS / MODEL_FILENAME
    if not text_model.is_file():
        _download(MODEL_URL, text_model, MODEL_SHA256)

    extract_runtime(SD_URL, SD_SHA256, "stable-diffusion", "sd-cli.exe")
    extract_runtime(LLAMA_URL, LLAMA_SHA256, "llama", "llama-server.exe")

    # Bundle the original-format SD1.5 OpenPose checkpoint expected by
    # stable-diffusion.cpp so pose editing works without a post-install download.
    controlnet_checkpoint = MODELS / "controlnet" / CONTROLNET_MODEL_FILENAME
    controlnet_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not controlnet_checkpoint.is_file():
        print("Downloading compatible OpenPose ControlNet...")
        _download(CONTROLNET_MODEL_URL, controlnet_checkpoint, CONTROLNET_MODEL_SHA256)
    if not controlnet_checkpoint.is_file() or controlnet_checkpoint.stat().st_size < 700_000_000:
        raise RuntimeError("OpenPose ControlNet checkpoint is missing or unexpectedly small")

    metadata = BUNDLE / "MODEL_SOURCES.txt"
    metadata.write_text(
        "Neiro offline bundle\\n"
        f"Image model: {SD_MODEL_NAME} ({SD_MODEL_REPO})\\n"
        f"Image model file: {SD_MODEL_FILENAME}\\n"
        f"Image model SHA256: {SD_MODEL_SHA256}\\n"
        "Image model license: check the original creator terms on Civitai model 2583, version 62528.\\n"
        f"Pose model: {CONTROLNET_MODEL_URL}\\n"
        f"Pose model SHA256: {CONTROLNET_MODEL_SHA256}\\n"
        "Pose model license: OpenRAIL-M; see the upstream model card.\\n"
        f"Text model: {MODEL_URL}\\n"
        "Text model license and usage conditions: see the publisher's model card.\\n"
        "CPU runtimes: stable-diffusion.cpp and llama.cpp; see their upstream licenses.\\n",
        encoding="utf-8",
    )

    required = [image_checkpoint, text_model, controlnet_checkpoint]
    missing_files = [str(path.relative_to(BUNDLE)) for path in required if not path.is_file()]
    if missing_files:
        raise RuntimeError("Bundle validation failed: " + ", ".join(missing_files))

    total = sum(path.stat().st_size for path in BUNDLE.rglob("*") if path.is_file())
    image_models = list((MODELS / "checkpoints").glob("*.safetensors")) + list((MODELS / "checkpoints").glob("*.ckpt"))
    if len(image_models) != 1 or image_models[0].name != SD_MODEL_FILENAME:
        raise RuntimeError(f"Expected exactly one image model, found: {[p.name for p in image_models]}")
    print(f"Offline payload ready: {total / (1024 ** 3):.2f} GiB")
    print(f"One image model bundled: {SD_MODEL_NAME}")
    print("Both local models, OpenPose ControlNet, and both CPU runtimes are included.")


if __name__ == "__main__":
    main()
