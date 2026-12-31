from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from huggingface_hub import snapshot_download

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
    LCM_LORA_FILENAME,
    LCM_LORA_SHA256,
    LCM_LORA_URL,
    SD_MODEL_DIRNAME,
    SD_MODEL_REPO,
    SD_MODEL_REVISION,
    SD_REQUIRED_FILES,
    SD_SHA256,
    SD_URL,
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

    image_model = MODELS / SD_MODEL_DIRNAME
    if not all((image_model / name).is_file() for name in SD_REQUIRED_FILES):
        print(f"Downloading {SD_MODEL_REPO}@{SD_MODEL_REVISION}...")
        snapshot_download(
            repo_id=SD_MODEL_REPO,
            revision=SD_MODEL_REVISION,
            local_dir=str(image_model),
            allow_patterns=[
                "model_index.json",
                "README.md",
                "LICENSE*",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "unet/*",
                "vae/*",
            ],
        )
    missing = [name for name in SD_REQUIRED_FILES if not (image_model / name).is_file()]
    if missing:
        raise RuntimeError("Image model is incomplete: " + ", ".join(missing))
    # local_dir uses this only as a resumable-download cache; model payloads
    # are already materialized in their final folders.
    shutil.rmtree(image_model / ".cache", ignore_errors=True)

    lora = MODELS / "loras" / LCM_LORA_FILENAME
    if not lora.is_file():
        _download(LCM_LORA_URL, lora, LCM_LORA_SHA256)

    text_model = MODELS / MODEL_FILENAME
    if not text_model.is_file():
        _download(MODEL_URL, text_model, MODEL_SHA256)

    extract_runtime(SD_URL, SD_SHA256, "stable-diffusion", "sd-cli.exe")
    extract_runtime(LLAMA_URL, LLAMA_SHA256, "llama", "llama-server.exe")

    metadata = BUNDLE / "MODEL_SOURCES.txt"
    metadata.write_text(
        "Neiro offline bundle\n"
        f"Image model: {SD_MODEL_REPO}\n"
        f"Image model revision: {SD_MODEL_REVISION}\n"
        "Image model license: CreativeML OpenRAIL-M (see the included model card).\n"
        f"LCM-LoRA: latent-consistency/lcm-lora-sdv1-5 ({LCM_LORA_SHA256})\n"
        f"Text model: {MODEL_URL}\n"
        "Text model license and usage conditions: see the publisher's model card.\n"
        "CPU runtimes: stable-diffusion.cpp and llama.cpp; see their upstream licenses.\n",
        encoding="utf-8",
    )

    required = [
        image_model / name for name in SD_REQUIRED_FILES
    ] + [lora, text_model]
    missing_files = [str(path.relative_to(BUNDLE)) for path in required if not path.is_file()]
    if missing_files:
        raise RuntimeError("Bundle validation failed: " + ", ".join(missing_files))

    total = sum(path.stat().st_size for path in BUNDLE.rglob("*") if path.is_file())
    print(f"Offline payload ready: {total / (1024 ** 3):.2f} GiB")
    print("Both local models and both CPU runtimes are included.")


if __name__ == "__main__":
    main()
