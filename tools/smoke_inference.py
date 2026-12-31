from __future__ import annotations

import tempfile
from pathlib import Path
import struct
import subprocess
import sys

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
    LCM_LORA_FILENAME,
    SD_MODEL_DIRNAME,
    TXT2IMG_DGL,
)
from neiro.safety import memory_snapshot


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

        engines_module.DATA_DIR = work / "data"
        engines_module.DATA_DIR.mkdir(parents=True, exist_ok=True)
        image_module.DATA_DIR = engines_module.DATA_DIR
        image_module.GENERATED_DIR = work / "generated"
        image_module.GENERATED_DIR.mkdir(parents=True, exist_ok=True)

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
        finally:
            llm.stop()
        if llm.process is not None:
            raise RuntimeError("llama-server did not stop after the text smoke test")

        # Then test the SD1.5 DGL path in isolation, using the same low-RAM profile.
        image_engine = ImageEngine()
        image_engine.model_path = MODELS / SD_MODEL_DIRNAME
        image_engine.runtime_dir = RUNTIME / "stable-diffusion"
        image_engine.lcm_lora_path = MODELS / "loras" / LCM_LORA_FILENAME

        # Validate both DGL programs before loading image weights. This catches
        # parser/scope/API mistakes separately from actual CPU inference.
        cli = image_engine._find_cli()
        if cli is None:
            raise RuntimeError("Bundled sd-cli.exe is missing")
        for script_name, script_source in (
            ("neiro-check-txt2img.dgl", TXT2IMG_DGL),
            ("neiro-check-img2img.dgl", IMG2IMG_DGL),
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
            "a single red apple on a plain light background, simple studio photo",
            steps=4,
            progress=lambda message: print(f"[image] {message}"),
        )
        payload = image.read_bytes()
        if len(payload) < 24 or payload[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("SD1.5 did not produce a valid PNG")
        width, height = struct.unpack(">II", payload[16:24])
        if max(width, height) > 384:
            raise RuntimeError(f"Image exceeds the 384px resource cap: {width}x{height}")
        print(f"[image] inference OK: {width}x{height}, {len(payload)} bytes")

        edited = image_engine.generate(
            "keep the apple composition and make the light softer",
            source_image=image,
            strength=0.25,
            steps=4,
            progress=lambda message: print(f"[edit] {message}"),
        )
        edited_payload = edited.read_bytes()
        if len(edited_payload) < 24 or edited_payload[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError("SD1.5 image editing did not produce a valid PNG")
        edit_width, edit_height = struct.unpack(">II", edited_payload[16:24])
        if max(edit_width, edit_height) > 384:
            raise RuntimeError(f"Edited image exceeds the 384px resource cap: {edit_width}x{edit_height}")
        print(f"[edit] inference OK: {edit_width}x{edit_height}, {len(edited_payload)} bytes")

    print("Neiro text, image generation and image editing integration tests passed.")


if __name__ == "__main__":
    main()
