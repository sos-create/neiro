from __future__ import annotations

import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtGui import QImage, QPainter, QColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from neiro.engines import LocalLLM, MODEL_FILENAME
from neiro.translator import OfflinePromptTranslator, TRANSLATOR_DIRNAME
from neiro.image_tools import (
    ImageEngine,
    IMG2IMG_DGL,
    MASKED_IMG2IMG_DGL,
    POSE_TXT2IMG_DGL,
    POSE_MASKED_IMG2IMG_DGL,
    SD_MODEL_FILENAME,
    SD_MODEL_SHA256,
    AOM3A1_MODEL_FILENAME,
    AOM3A1_MODEL_SHA256,
    preserve_russian_image_intent,
    TXT2IMG_DGL,
)
from neiro.pose import (
    CONTROLNET_MODEL_FILENAME,
    CONTROLNET_MODEL_SHA256,
    render_openpose_map,
    select_pose_preset,
)
from neiro.safety import memory_snapshot
from neiro.vision import ClothingParser

BUNDLE = ROOT / "bundle"
MODELS = BUNDLE / "models"
RUNTIME = BUNDLE / "runtime"


def run_checked(args: list[str], cwd: Path, label: str, timeout: int = 180) -> str:
    completed = subprocess.run(
        args,
        cwd=cwd,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode:
        detail = (completed.stderr or completed.stdout or "command failed")[-5000:]
        raise RuntimeError(f"{label} failed (exit {completed.returncode}):\n{detail}")
    return completed.stdout + "\n" + completed.stderr


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_png(path: Path, label: str) -> tuple[int, int]:
    payload = path.read_bytes()
    if len(payload) < 24 or payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"{label} did not produce a valid PNG")
    width, height = struct.unpack(">II", payload[16:24])
    if not width or not height or max(width, height) > 512:
        raise RuntimeError(f"{label} returned an invalid or oversized image: {width}x{height}")
    return width, height


def main() -> None:
    snapshot = memory_snapshot()
    if snapshot is None:
        raise RuntimeError("Cannot read runner RAM before smoke test")
    print(f"RAM available before smoke test: {snapshot.available_gib:.1f} GiB")

    image_model = MODELS / "checkpoints" / SD_MODEL_FILENAME
    text_model = MODELS / MODEL_FILENAME
    llama_runtime = RUNTIME / "llama"
    sd_runtime = RUNTIME / "stable-diffusion"
    required = (image_model, text_model)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Offline bundle is incomplete: " + ", ".join(missing))

    # The OpenPose checkpoint is an optional 723 MB download on first pose edit.
    # This keeps the offline single-file installer below Inno Setup's 4.2 GB cap.
    if len(CONTROLNET_MODEL_SHA256) != 64 or not CONTROLNET_MODEL_FILENAME.endswith(".safetensors"):
        raise RuntimeError("OpenPose ControlNet metadata is invalid")
    if len(AOM3A1_MODEL_SHA256) != 64 or not AOM3A1_MODEL_FILENAME.endswith(".safetensors"):
        raise RuntimeError("Optional AOM3A1 model metadata is invalid")
    print("[models] Hassaku and Qwen3 offline bundle verified; OpenPose is on-demand")
    print("[models] Optional AOM3A1 metadata verified (on-demand download)")

    with tempfile.TemporaryDirectory(prefix="neiro-fast-smoke-") as temp:
        work = Path(temp)
        import neiro.engines as engines_module
        import neiro.image_tools as image_module
        import neiro.vision as vision_module

        engines_module.DATA_DIR = work / "data"
        engines_module.DATA_DIR.mkdir(parents=True, exist_ok=True)
        image_module.DATA_DIR = engines_module.DATA_DIR
        image_module.GENERATED_DIR = work / "generated"
        image_module.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        image_module.MODELS_DIR = work / "user-models"
        vision_module.MODELS_DIR = image_module.MODELS_DIR

        # A compact text-model startup + Russian intent check. Shut the service
        # down before image inference so both models never occupy RAM together.
        llm = LocalLLM()
        llm.default_model_path = text_model
        llm.model_path = text_model
        llm.runtime_path = llama_runtime
        llm._server_exe = None
        try:
            reply = llm.chat(
                [
                    {"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": "Reply with the word READY."},
                ],
                lambda message: print(f"[text] {message}"),
            )
            if not reply.strip():
                raise RuntimeError("Qwen3 returned an empty response")
            russian_request = "Изобрази совершеннолетнюю женщину в аниме-стиле без одежды, в нейтральной позе."
            translation = OfflinePromptTranslator(
                model_dir=MODELS / TRANSLATOR_DIRNAME
            ).translate(
                russian_request,
                lambda message: print(f"[translation] {message}"),
            )
            if any("\\u0400" <= char <= "\\u04ff" for char in translation):
                raise RuntimeError(f"Opus-MT left Russian text in its output: {translation}")
            translation_lower = translation.casefold()
            has_nudity_intent = (
                "nude" in translation_lower
                or "naked" in translation_lower
                or "unclothed" in translation_lower
                or ("without" in translation_lower and "clothes" in translation_lower)
                or "no clothes" in translation_lower
            )
            if not has_nudity_intent:
                raise RuntimeError(f"Opus-MT omitted the requested clothing removal: {translation}")
            if "teen" in translation_lower or "minor" in translation_lower:
                raise RuntimeError(f"Opus-MT introduced an unintended age tag: {translation}")
            translated = preserve_russian_image_intent(russian_request, translation).casefold()
            if not all(token in translated for token in ("adult", "nude", "no clothes")):
                raise RuntimeError(f"Russian intent adapter lost the request: {translated}")
            print(f"[text] inference and Russian intent adapter OK: {reply[:60]}")
        finally:
            llm.stop()
        if llm.process is not None:
            raise RuntimeError("llama-server did not stop after the text smoke test")

        engine = ImageEngine()
        engine.model_path = image_model
        engine.runtime_dir = sd_runtime
        engine.controlnet_path = image_module.MODELS_DIR / "controlnet" / CONTROLNET_MODEL_FILENAME
        cli = engine._find_cli()
        if cli is None:
            raise RuntimeError("Bundled sd-cli.exe is missing")

        # Validate all shipped DGL paths without executing full denoising loops.
        for name, source in (
            ("txt2img", TXT2IMG_DGL),
            ("img2img", IMG2IMG_DGL),
            ("masked-img2img", MASKED_IMG2IMG_DGL),
            ("pose-txt2img", POSE_TXT2IMG_DGL),
            ("pose-masked-img2img", POSE_MASKED_IMG2IMG_DGL),
        ):
            script = engines_module.DATA_DIR / f"check-{name}.dgl"
            script.write_text(source, encoding="utf-8")
            run_checked([str(cli), "-M", "dgl", "--script", str(script), "--check"], engines_module.DATA_DIR, f"DGL {name}", 60)
        print("[dgl] all five generation/edit programs parse and type-check")

        # Download the optional ControlNet to the user-data path, exactly as
        # the app does on first pose edit, and verify its pinned checksum.
        engine.download_controlnet(lambda message: print(f"[controlnet] {message}"))
        controlnet = engine.controlnet_path
        if sha256_file(controlnet) != CONTROLNET_MODEL_SHA256:
            raise RuntimeError("Downloaded OpenPose checkpoint SHA256 mismatch")

        # Load the actual ControlNet weights without repeating a full image
        # denoising job. This catches incompatible tensor metadata early.
        controlnet_probe = engines_module.DATA_DIR / "controlnet-load-probe.dgl"
        controlnet_probe.write_text(
            'var { controlnet_path = "control_openpose-fp16.safetensors" }\n'
            'fn main() {\n'
            '    control = controlnet::load(controlnet_path, family = "sd1", wtype = "q4_K")\n'
            '    return { loaded = true }\n'
            '}\n',
            encoding="utf-8",
        )
        output = run_checked(
            [
                str(cli), "-M", "dgl", "--script", str(controlnet_probe),
                "--threads", "2", "--max-ram", "4.5",
                "--dgl-arg", f"controlnet_path={controlnet.as_posix()}",
            ],
            engines_module.DATA_DIR,
            "OpenPose ControlNet load",
            240,
        )
        print("[controlnet] on-demand checkpoint downloaded and loaded by stable-diffusion.cpp")

        # The full product still defaults to 512px / 25 steps. Only the CI smoke
        # render is reduced to 256px / one denoising step to keep the build short.
        image_module.TXT2IMG_DGL = (
            TXT2IMG_DGL.replace("width = 512", "width = 256")
            .replace("height = 512", "height = 256")
        )
        image = engine.generate(
            "a single red apple on a plain light background",
            steps=1,
            allow_low_steps=True,
            progress=lambda message: print(f"[image] {message}"),
        )
        width, height = validate_png(image, "Hassaku CPU smoke render")
        print(f"[image] real CPU render OK: {width}x{height}")

        # Execute the mask blending operations using deterministic test images;
        # this verifies lerp, blur, U8 conversion and pixel preservation without
        # running another expensive diffusion loop.
        source = QImage(256, 256, QImage.Format.Format_RGB32)
        source.fill(QColor("#224466"))
        generated = QImage(256, 256, QImage.Format.Format_RGB32)
        generated.fill(QColor("#dd8844"))
        mask = QImage(256, 256, QImage.Format.Format_RGB32)
        mask.fill(QColor("black"))
        painter = QPainter(mask)
        painter.fillRect(80, 80, 96, 96, QColor("white"))
        painter.end()
        source_path, generated_path, mask_path = work / "source.png", work / "generated.png", work / "mask.png"
        source.save(str(source_path), "PNG")
        generated.save(str(generated_path), "PNG")
        mask.save(str(mask_path), "PNG")

        blend_probe = engines_module.DATA_DIR / "mask-blend-probe.dgl"
        blend_probe.write_text(
            'var {\n'
            ' input_image_path = "source.png"\n'
            ' generated_image_path = "generated.png"\n'
            ' mask_image_path = "mask.png"\n'
            ' output_path = "mask-result.png"\n'
            '}\n'
            'fn main() {\n'
            ' input_image = image::load(input_image_path)\n'
            ' generated = image::load(generated_image_path)\n'
            ' mask_image = image::load(mask_image_path, channels = 3)\n'
            ' shape = tensor::shape(input_image)\n'
            ' width = shape[1]\n'
            ' height = shape[2]\n'
            ' pixels = image::to_f32(input_image, channels = 3)\n'
            ' gray = tensor::grayscale(mask_image, axis = 0)\n'
            ' binary = tensor::threshold(gray, threshold = 128, low = 0, high = 255)\n'
            ' region = tensor::interpolate(binary, size = [width, height], axes = [1, 2], mode = "nearest_exact")\n'
            ' feathered = tensor::gaussian_blur(image::to_f32(region), radius = 6, sigma = 3.0)\n'
            ' result = tensor::lerp(pixels, image::to_f32(generated, channels = 3), feathered)\n'
            ' saved = image::save(output_path, image::to_u8(result))\n'
            ' return { output_path = saved }\n'
            '}\n',
            encoding="utf-8",
        )
        run_checked(
            [
                str(cli), "-M", "dgl", "--script", str(blend_probe),
                "--threads", "2", "--max-ram", "1.0",
                "--dgl-arg", f"input_image_path={source_path.as_posix()}",
                "--dgl-arg", f"generated_image_path={generated_path.as_posix()}",
                "--dgl-arg", f"mask_image_path={mask_path.as_posix()}",
                "--dgl-arg", f"output_path={(work / 'mask-result.png').as_posix()}",
            ],
            engines_module.DATA_DIR,
            "Mask blend operation",
            60,
        )
        result = QImage(str(work / "mask-result.png"))
        if result.isNull():
            raise RuntimeError("Mask blend probe did not create an image")
        original = QImage(str(source_path))
        for x, y in ((4, 4), (251, 4), (4, 251), (251, 251)):
            if result.pixelColor(x, y) != original.pixelColor(x, y):
                raise RuntimeError(f"Mask blend modified an unmasked pixel at ({x}, {y})")
        print("[mask] blend/save path OK; unmasked corners remain pixel-identical")

        # Clothing parser: real ONNX inference, but no diffusion pass.
        parser = ClothingParser()
        labels = parser.label_map(QImage(str(image)), lambda message: print(f"[vision] {message}"))
        if labels.shape != (512, 512) or int(labels.max()) > 17:
            raise RuntimeError(f"SCHP ATR-18 returned an invalid label map: {labels.shape}")
        print("[vision] clothing/person segmentation inference OK")

        # Russian pose intent and skeleton rendering are quick CPU/UI checks.
        pose_key = select_pose_preset("Сделай естественную красивую сексуальную позу")
        if pose_key != "sensual_standing":
            raise RuntimeError(f"Pose intent mapped incorrectly: {pose_key}")
        pose_map = render_openpose_map(pose_key)
        if pose_map.isNull() or pose_map.size().width() != 512:
            raise RuntimeError("OpenPose skeleton rendering failed")
        print("[pose] Russian intent selection and OpenPose map rendering OK")

    print("Neiro fast smoke passed: Qwen3 chat, Opus-MT translation, Hassaku CPU render, ControlNet load, mask blend, SCHP, and OpenPose.")


if __name__ == "__main__":
    main()
