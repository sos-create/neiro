from __future__ import annotations

import gc
import tempfile
from pathlib import Path
import struct
import subprocess
import sys

from PySide6.QtGui import QImage, QPainter, QColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from neiro.engines import LocalLLM, MODEL_FILENAME
from neiro.image_tools import (
    ImageEngine,
    IMG2IMG_DGL,
    MASKED_IMG2IMG_DGL,
    POSE_TXT2IMG_DGL,
    POSE_MASKED_IMG2IMG_DGL,
    SD_MODEL_FILENAME,
    IMAGE_PROMPT_TRANSLATION_SYSTEM_PROMPT,
    preserve_russian_image_intent,
    TXT2IMG_DGL,
)
from neiro.safety import memory_snapshot
from neiro.pose import render_openpose_map, select_pose_preset
from neiro.vision import ClothingParser


BUNDLE = ROOT / "bundle"
MODELS = BUNDLE / "models"
RUNTIME = BUNDLE / "runtime"


def main() -> None:
    snapshot = memory_snapshot()
    if snapshot is None:
        raise RuntimeError("Cannot read runner RAM before inference test")
    print(f"RAM available before integration test: {snapshot.available_gib:.1f} GiB")

    with tempfile.TemporaryDirectory(prefix="neiro-inference-smoke-") as temp:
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

        # First test the text model and shut it down before image inference.
        text_model = MODELS / MODEL_FILENAME
        text_server = RUNTIME / "llama"
        if not text_model.is_file() or not any(text_server.rglob("llama-server.exe")):
            raise RuntimeError("Bundled Qwen3 model or llama-server.exe is missing")

        llm = LocalLLM()
        llm.default_model_path = text_model
        llm.model_path = text_model
        llm.runtime_path = text_server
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
            print(f"[text] inference OK: {reply[:120]}")
            translation = llm.chat(
                [
                    {"role": "system", "content": IMAGE_PROMPT_TRANSLATION_SYSTEM_PROMPT},
                    {"role": "user", "content": "Изобрази совершеннолетнюю женщину в аниме-стиле без одежды, в нейтральной позе."},
                ],
                lambda message: print(f"[translation] {message}"),
            )
            normalized_prompt = preserve_russian_image_intent(
                "Изобрази совершеннолетнюю женщину в аниме-стиле без одежды, в нейтральной позе.",
                translation,
            )
            translated_lower = normalized_prompt.casefold()
            if not all(word in translated_lower for word in ("adult", "nude", "no clothes")):
                raise RuntimeError(f"Russian-to-anime-tag intent adapter lost the nude request: {normalized_prompt}")
            print(f"[translation] Qwen3: {translation[:120]}")
            print(f"[translation] Final image prompt: {normalized_prompt[:180]}")
        finally:
            llm.stop()
        if llm.process is not None:
            raise RuntimeError("llama-server did not stop after the text smoke test")

        # First test the bundled Hassaku checkpoint in isolation.
        image_engine = ImageEngine()
        image_engine.model_path = MODELS / "checkpoints" / SD_MODEL_FILENAME
        image_engine.runtime_dir = RUNTIME / "stable-diffusion"

        # Keep the CI integration run representative but bounded on hosted CPU.
        # The shipped application still defaults to 512x512; only this smoke
        # test uses 256x256 and the minimum supported 15 denoising steps.
        image_module.TXT2IMG_DGL = (
            image_module.TXT2IMG_DGL.replace("width = 512", "width = 256")
            .replace("height = 512", "height = 256")
        )
        image_module.POSE_TXT2IMG_DGL = (
            image_module.POSE_TXT2IMG_DGL.replace("width = 512", "width = 256")
            .replace("height = 512", "height = 256")
        )

        # Validate both DGL programs before loading image weights. This catches
        # parser/scope/API mistakes separately from actual CPU inference.
        cli = image_engine._find_cli()
        if cli is None:
            raise RuntimeError("Bundled sd-cli.exe is missing")
        for script_name, script_source in (
            ("neiro-check-txt2img.dgl", TXT2IMG_DGL),
            ("neiro-check-img2img.dgl", IMG2IMG_DGL),
            ("neiro-check-masked-img2img.dgl", MASKED_IMG2IMG_DGL),
            ("neiro-check-pose-txt2img.dgl", POSE_TXT2IMG_DGL),
            ("neiro-check-pose-masked-img2img.dgl", POSE_MASKED_IMG2IMG_DGL),
        ):
            script_path = engines_module.DATA_DIR / script_name
            script_path.write_text(script_source, encoding="utf-8")
            checked = subprocess.run(
                [str(cli), "-M", "dgl", "--script", str(script_path), "--check"],
                cwd=engines_module.DATA_DIR,
                text=True, capture_output=True, encoding="utf-8", errors="replace",
                timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if checked.returncode != 0:
                raise RuntimeError(
                    f"DGL validation failed for {script_name}:\\n"
                    f"{(checked.stderr or checked.stdout)[-4000:]}"
                )
            print(f"[dgl] {script_name}: syntax and type check OK")

        image = image_engine.generate(
            "a single red apple on a plain light background, detailed studio photograph",
            steps=15,
            progress=lambda message: print(f"[image] {message}"),
        )
        payload = image.read_bytes()
        if len(payload) < 24 or payload[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("SD1.5 did not produce a valid PNG")
        width, height = struct.unpack(">II", payload[16:24])
        if max(width, height) > 512:
            raise RuntimeError(f"Image exceeds the 512px resource cap: {width}x{height}")
        print(f"[image] inference OK: {width}x{height}, {len(payload)} bytes")

        # Exercise the optional clothing parser with its pinned INT8 ONNX weights.
        parser = ClothingParser()
        parsed = parser.label_map(QImage(str(image)), lambda message: print(f"[vision] {message}"))
        if parsed.shape != (512, 512) or int(parsed.max()) > 17:
            raise RuntimeError(f"SCHP ATR-18 returned an invalid label map: {parsed.shape}")
        print(f"[vision] SCHP ATR-18 inference OK: shape={parsed.shape}, labels={len(set(parsed.reshape(-1).tolist()))}")
        del parser, parsed
        gc.collect()

        # The pose preset maps must render usable OpenPose hints at the model size.
        pose_key = select_pose_preset("Сделай красивую сексуальную позу")
        if pose_key != "sensual_standing":
            raise RuntimeError(f"Pose intent was mapped incorrectly: {pose_key}")
        pose_map = render_openpose_map(pose_key)
        pose_file = work / "openpose-hint.png"
        if pose_map.size().width() != 512 or not pose_map.save(str(pose_file), "PNG"):
            raise RuntimeError("OpenPose hint generation failed")
        if pose_map.isNull():
            raise RuntimeError("OpenPose hint is empty")
        print(f"[pose] OpenPose preset OK: {pose_key}")


        edited = image_engine.generate(
            "keep the same apple, shape and composition; make the studio light softer",
            source_image=image,
            strength=0.25,
            steps=15,
            progress=lambda message: print(f"[edit] {message}"),
        )
        edited_payload = edited.read_bytes()
        if len(edited_payload) < 24 or edited_payload[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("SD1.5 image editing did not produce a valid PNG")
        edit_width, edit_height = struct.unpack(">II", edited_payload[16:24])
        if max(edit_width, edit_height) > 512:
            raise RuntimeError(f"Edited image exceeds the 512px resource cap: {edit_width}x{edit_height}")
        print(f"[edit] inference OK: {edit_width}x{edit_height}, {len(edited_payload)} bytes")

        # Exercise masked editing. The checker mask is confined to a central
        # patch; pixels far outside the mask must remain identical to the source.
        mask_image = QImage(width, height, QImage.Format.Format_Grayscale8)
        mask_image.fill(0)
        painter = QPainter(mask_image)
        painter.fillRect(width // 3, height // 3, width // 3, height // 3, QColor("white"))
        painter.end()
        mask_path = work / "edit-mask.png"
        if not mask_image.save(str(mask_path), "PNG"):
            raise RuntimeError("Could not save the synthetic inpaint mask")
        masked_edit = image_engine.generate(
            "keep the same apple and composition; change only the selected region",
            source_image=image,
            mask_image=mask_path,
            strength=0.80,
            steps=15,
            progress=lambda message: print(f"[masked edit] {message}"),
        )
        masked_payload = masked_edit.read_bytes()
        if len(masked_payload) < 24 or masked_payload[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("Masked img2img did not produce a valid PNG")
        masked_width, masked_height = struct.unpack(">II", masked_payload[16:24])
        if max(masked_width, masked_height) > 512:
            raise RuntimeError(f"Masked edit exceeds the 512px resource cap: {masked_width}x{masked_height}")
        source_check = QImage(str(image))
        result_check = QImage(str(masked_edit))
        for x, y in ((4, 4), (width - 5, 4), (4, height - 5), (width - 5, height - 5)):
            if source_check.pixelColor(x, y) != result_check.pixelColor(x, y):
                raise RuntimeError(f"Unmasked source pixel changed at ({x}, {y})")
        print(f"[masked edit] inference OK; unmasked corners are pixel-identical: {masked_width}x{masked_height}")

        # Exercise the actual ControlNet + mask path on CPU (not merely DGL parsing).
        pose_edited = image_engine.generate(
            "same adult character, natural elegant pose, preserve face and hairstyle",
            source_image=image,
            mask_image=mask_path,
            pose_image=pose_file,
            strength=0.82,
            steps=15,
            progress=lambda message: print(f"[pose edit] {message}"),
        )
        pose_payload = pose_edited.read_bytes()
        if len(pose_payload) < 24 or pose_payload[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("Pose-controlled masked edit did not produce a valid PNG")
        pose_width, pose_height = struct.unpack(">II", pose_payload[16:24])
        if max(pose_width, pose_height) > 512:
            raise RuntimeError(f"Pose edit exceeds the 512px resource cap: {pose_width}x{pose_height}")
        pose_source_check = QImage(str(image))
        pose_result_check = QImage(str(pose_edited))
        for x, y in ((4, 4), (width - 5, 4), (4, height - 5), (width - 5, height - 5)):
            if pose_source_check.pixelColor(x, y) != pose_result_check.pixelColor(x, y):
                raise RuntimeError(f"Pose edit changed an unmasked source pixel at ({x}, {y})")
        print(f"[pose edit] ControlNet + mask inference OK; exterior pixels preserved: {pose_width}x{pose_height}")

        # Download and run the second selectable checkpoint. Verify the actual
        # weights and CPU inference, not just its UI metadata.
        image_engine.select_model("aom3a1")
        if not image_engine._model_is_ready():
            image_engine.download_model(lambda message: print(f"[AOM3A1 download] {message}"))
        aom_image = image_engine.generate(
            "masterpiece, best quality, anime illustration, 1girl, adult woman, nude, "
            "nsfw, full body, standing, neutral pose, simple background",
            steps=15,
            progress=lambda message: print(f"[AOM3A1] {message}"),
        )
        aom_payload = aom_image.read_bytes()
        if len(aom_payload) < 24 or aom_payload[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("AOM3A1 did not produce a valid PNG")
        aom_width, aom_height = struct.unpack(">II", aom_payload[16:24])
        if max(aom_width, aom_height) > 512:
            raise RuntimeError(f"AOM3A1 output exceeds the 512px resource cap: {aom_width}x{aom_height}")
        print(f"[AOM3A1] inference OK: {aom_width}x{aom_height}, {len(aom_payload)} bytes")

    print("Neiro text, Russian prompt translation, Hassaku, AOM3A1, SCHP clothing analysis, OpenPose maps, masked img2img, and ControlNet pose-edit tests passed.")


if __name__ == "__main__":
    main()
