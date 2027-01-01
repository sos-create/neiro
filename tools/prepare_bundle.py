from __future__ import annotations

import shutil
import sys
import urllib.request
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

# The license is the original CircleStone Labs model license. The converted
# GGUF files and their component provenance are documented by the quantizer.
ANIMA_LICENSE_REPO = "https://huggingface.co/Pentium95/Anima-Turbo-v1.2-GGUF"
ANIMA_LICENSE_REVISION = "3fa3bdb6c237cd3abcdc0087e163ed4effe10db1"
ANIMA_QUANT_REPO = "https://huggingface.co/ifsin/Anima-Aesthetic"
LICENSE_DOCUMENT = (
    "LICENSE-ANIMA-CircleStone.md",
    f"{ANIMA_LICENSE_REPO}/resolve/{ANIMA_LICENSE_REVISION}/LICENSE.md",
    ("CircleStone Labs Non-Commercial License v1.2", "3. Distribution", "2(e)"),
    10_000,
)
NOTICE_FILENAME = "NOTICE-ANIMA.txt"
NOTICE_TEXT = """Neiro model provenance and attribution

This installation includes third-party GGUF conversions from:
https://huggingface.co/ifsin/Anima-Aesthetic

Included files:
- Anima Aesthetic 1.1 Q4_K diffusion model, converted from Anima by CircleStone Labs.
- Qwen3-0.6B-Base Q8_0 text encoder.
- Qwen Image VAE F16 image decoder.

These GGUF files are conversions of other people's work. They are not official
releases and are not endorsed by CircleStone Labs, the Turbo LoRA author, or NVIDIA.
The Anima Aesthetic model and its derivatives are subject to the CircleStone Labs
Non-Commercial License v1.2. As a derivative of NVIDIA Cosmos-Predict2, Anima is
also subject to the NVIDIA Open Model License Agreement. The non-commercial
restriction applies to the model weights; consult the original license and model
card for the terms applicable to generated images and all other use.

Upstream source and model card:
https://huggingface.co/ifsin/Anima-Aesthetic
https://huggingface.co/circlestone-labs/Anima

Original Anima license:
https://huggingface.co/circlestone-labs/Anima

Quantized model checksum manifest:
https://huggingface.co/ifsin/Anima-Aesthetic/blob/main/SHA256SUMS
"""


def fetch_file(name: str, url: str, sha: str, minimum_bytes: int) -> Path:
    destination = MODELS / name
    if destination.exists() and destination.stat().st_size < minimum_bytes:
        destination.unlink()
    if not destination.is_file():
        print(f"Downloading Anima Aesthetic component: {name}")
        _download(url, destination, sha, lambda message: print(f"  {message}"))
    if not destination.is_file() or destination.stat().st_size < minimum_bytes:
        raise RuntimeError(f"Anima Aesthetic component is incomplete or too small: {name}")
    return destination


def prepare_compliance_documents() -> None:
    """Bundle and validate the upstream model license plus a deterministic provenance notice."""
    filename, url, markers, minimum_bytes = LICENSE_DOCUMENT
    destination = BUNDLE / filename
    if not destination.is_file() or destination.stat().st_size < minimum_bytes:
        print(f"Downloading required model license: {filename}")
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Neiro-build/1.0 (model-license-compliance)"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        document = payload.decode("utf-8-sig")
        missing = [marker for marker in markers if marker not in document]
        if len(payload) < minimum_bytes or missing:
            raise RuntimeError(
                f"Upstream license {filename} failed validation; missing markers: {missing}"
            )
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            temporary.write_bytes(payload)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    document = destination.read_text(encoding="utf-8-sig")
    missing = [marker for marker in markers if marker not in document]
    if destination.stat().st_size < minimum_bytes or missing:
        raise RuntimeError(
            f"Bundled model license {filename} is incomplete; missing markers: {missing}"
        )
    print(f"Validated and bundled: {filename}")

    notice = BUNDLE / NOTICE_FILENAME
    temporary = notice.with_suffix(notice.suffix + ".part")
    try:
        temporary.write_text(NOTICE_TEXT, encoding="utf-8")
        temporary.replace(notice)
    finally:
        temporary.unlink(missing_ok=True)

    notice_text = notice.read_text(encoding="utf-8")
    required_notice = (
        ANIMA_QUANT_REPO,
        "Anima Aesthetic 1.1 Q4_K",
        "Qwen3-0.6B-Base Q8_0",
        "Qwen Image VAE F16",
        "not endorsed by CircleStone Labs",
        "CircleStone Labs Non-Commercial License v1.2",
        "NVIDIA Open Model License Agreement",
    )
    missing_notice = [marker for marker in required_notice if marker not in notice_text]
    if notice.stat().st_size < 500 or missing_notice:
        raise RuntimeError(
            f"Generated provenance notice failed validation; missing markers: {missing_notice}"
        )
    print(f"Generated and validated: {NOTICE_FILENAME}")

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
    prepare_compliance_documents()

    required = [MODELS / item[0] for item in MODEL_FILES]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Missing Anima Aesthetic components: " + ", ".join(missing))

    metadata = BUNDLE / "MODEL_SOURCES.txt"
    metadata.write_text(
        "Neiro image engine: Anima Aesthetic 1.1 Q4_K (single native Russian-prompt generator)\n"
        f"Diffusion model: {ANIMA_MODEL_URL}\n"
        f"Diffusion SHA256: {ANIMA_MODEL_SHA256}\n"
        f"Text encoder: {ANIMA_TEXT_URL}\n"
        f"Text encoder SHA256: {ANIMA_TEXT_SHA256}\n"
        f"VAE: {ANIMA_VAE_URL}\n"
        f"VAE SHA256: {ANIMA_VAE_SHA256}\n"
        f"CPU runtime: {SD_URL}\n"
        f"CPU runtime SHA256: {SD_SHA256}\n"
        "The Anima model is licensed under CircleStone Labs Non-Commercial License v1.2.\n",
        encoding="utf-8",
    )
    total = sum(path.stat().st_size for path in BUNDLE.rglob("*") if path.is_file())
    print(f"Anima Aesthetic bundle ready: {total / GIB:.2f} GiB")
    print("Bundled: Anima Aesthetic 1.1 Q4_K + native Qwen3-0.6B Q8 encoder + Qwen Image VAE + Windows CPU runtime.")
    print("Anima supports safe/sensitive/nsfw/explicit prompt tags. Russian text is passed to the native Qwen3 encoder; no translator is included.")


if __name__ == "__main__":
    main()
