from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtGui import QImage

import neiro.image_tools as image_tools
from neiro.image_tools import (
    ANIMA_TXT2IMG_DGL,
    ANIMA_IMG2IMG_DGL,
    ANIMA_MASKED_IMG2IMG_DGL,
    IMAGE_PROCESS_RAM_LIMIT_GIB,
    IMAGE_MANAGED_WEIGHT_RAM_GIB,
    IMAGE_STEPS,
    ImageEngine,
    prepare_source_image,
    prepare_source_mask,
)
from neiro.safety import DiskSpaceError


def test_only_one_native_anima_pipeline_is_configured():
    assert "Anima Turbo v1.2" in image_tools.ANIMA_MODEL_NAME
    assert "load_dit(model_path, family = \"anima\"" in ANIMA_TXT2IMG_DGL
    assert "load_text_encoder(text_path, family = \"anima\"" in ANIMA_TXT2IMG_DGL
    assert "load_vae(vae_path, family = \"anima\"" in ANIMA_TXT2IMG_DGL
    assert "translate" not in ANIMA_TXT2IMG_DGL.casefold()
    assert IMAGE_STEPS == 8
    assert image_tools.IMAGE_MIN_FREE_RAM_GIB == 2.0
    assert IMAGE_MANAGED_WEIGHT_RAM_GIB < IMAGE_PROCESS_RAM_LIMIT_GIB <= 6.0


def test_anima_turbo_uses_official_fast_profile():
    assert "guided = pos" in ANIMA_TXT2IMG_DGL
    assert "negative_prompt" not in ANIMA_TXT2IMG_DGL
    assert "cfg_scale" not in ANIMA_TXT2IMG_DGL
    assert 'method = "euler"' in ANIMA_TXT2IMG_DGL
    assert "steps = 8" in ANIMA_TXT2IMG_DGL
    assert "Euler" not in ANIMA_TXT2IMG_DGL
    for script in (ANIMA_TXT2IMG_DGL, ANIMA_IMG2IMG_DGL, ANIMA_MASKED_IMG2IMG_DGL):
        assert "negative_prompt" not in script
        assert "negative = encode_prompt" not in script
        assert "guided = pos" in script


def test_edit_templates_use_same_anima_model_and_no_extra_networks():
    for script in (ANIMA_IMG2IMG_DGL, ANIMA_MASKED_IMG2IMG_DGL):
        assert 'family = "anima"' in script
        assert 'load_dit(model_path' in script
        assert 'load_text_encoder(text_path' in script
        assert 'load_vae(vae_path' in script
    assert "tensor::lerp" in ANIMA_MASKED_IMG2IMG_DGL
    assert "controlnet" not in ANIMA_MASKED_IMG2IMG_DGL.casefold()


def test_source_image_is_downscaled_to_512_and_64_aligned(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    image = QImage(1600, 1200, QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(source), "PNG")
    monkeypatch.setattr(image_tools, "DATA_DIR", tmp_path / "workspace")
    prepared, cleanup = prepare_source_image(source)
    assert cleanup
    assert prepared.exists()
    scaled = QImage(str(prepared))
    assert max(scaled.width(), scaled.height()) <= 512
    assert scaled.width() % 64 == 0
    assert scaled.height() % 64 == 0


def test_mask_is_resized_to_source_and_saved(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    image = QImage(512, 512, QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(source), "PNG")
    image2 = QImage(256, 256, QImage.Format.Format_RGB32)
    image2.fill(0xFFFFFFFF)
    assert image2.save(str(mask), "PNG")
    monkeypatch.setattr(image_tools, "DATA_DIR", tmp_path / "workspace")
    prepared, cleanup = prepare_source_mask(mask, source)
    assert cleanup and prepared.exists()
    assert QImage(str(prepared)).size() == QImage(str(source)).size()


def test_generation_passes_russian_prompt_and_enforces_ram_budget(tmp_path, monkeypatch):
    engine = ImageEngine()
    engine.model_path = tmp_path / "anima.gguf"
    engine.text_path = tmp_path / "qwen.safetensors"
    engine.vae_path = tmp_path / "vae.safetensors"
    for path in (engine.model_path, engine.text_path, engine.vae_path):
        path.write_bytes(b"test")
    engine.runtime_dir = tmp_path / "runtime"
    cli = engine.runtime_dir / "sd-cli.exe"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(b"cli")
    monkeypatch.setattr(engine, "_find_cli", lambda: cli)
    monkeypatch.setattr(image_tools, "DATA_DIR", tmp_path / "workspace")
    monkeypatch.setattr(image_tools, "GENERATED_DIR", tmp_path / "generated")
    monkeypatch.setattr(image_tools, "ensure_data_dirs", lambda: (tmp_path / "workspace").mkdir(exist_ok=True))
    monkeypatch.setattr(image_tools, "require_available_memory", lambda *_a, **_k: None)
    monkeypatch.setattr(image_tools, "require_free_disk", lambda *_a, **_k: None)

    captured = {}
    def fake_run(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        output_arg = next(a.split("=", 1)[1] for a in args if a.startswith("output_path="))
        output = Path(output_arg.replace("%05d", "00000"))
        output.parent.mkdir(parents=True, exist_ok=True)
        result = QImage(512, 512, QImage.Format.Format_RGB32)
        result.fill(0xFF224466)
        assert result.save(str(output), "PNG")
        class Completed:
            returncode = 0
            stdout = ""
            stderr = ""
        return Completed()

    monkeypatch.setattr(image_tools, "run_in_memory_limited_job", fake_run)
    prompt = "Совершеннолетняя аниме-девушка с серебряными волосами и красными глазами"
    result = engine.generate(prompt, steps=8)

    assert result.is_file()
    args = captured["args"]
    assert any(arg == f"prompt={prompt}" for arg in args)
    assert "--max-ram" in args
    assert args[args.index("--max-ram") + 1] == f"{IMAGE_MANAGED_WEIGHT_RAM_GIB:.1f}"
    assert captured["kwargs"]["memory_limit_gib"] == IMAGE_PROCESS_RAM_LIMIT_GIB
    assert captured["kwargs"]["timeout"] == 3600
    assert not any("negative_prompt=" in arg for arg in args)
    assert not any("cfg_scale=" in arg for arg in args)


def test_generation_stops_when_disk_space_is_low(tmp_path, monkeypatch):
    engine = ImageEngine()
    engine.model_path = tmp_path / "anima.gguf"
    engine.text_path = tmp_path / "qwen.safetensors"
    engine.vae_path = tmp_path / "vae.safetensors"
    for path in (engine.model_path, engine.text_path, engine.vae_path):
        path.write_bytes(b"test")
    cli = tmp_path / "sd-cli.exe"
    cli.write_bytes(b"cli")
    monkeypatch.setattr(engine, "_find_cli", lambda: cli)
    monkeypatch.setattr(image_tools, "ensure_data_dirs", lambda: None)
    monkeypatch.setattr(image_tools, "require_available_memory", lambda *_a, **_k: None)
    monkeypatch.setattr(
        image_tools, "require_free_disk",
        lambda *_a, **_k: (_ for _ in ()).throw(DiskSpaceError("Недостаточно места")),
    )
    monkeypatch.setattr(
        image_tools, "run_in_memory_limited_job",
        lambda *_a, **_k: pytest.fail("sd-cli must not start when the disk is full"),
    )
    with pytest.raises(DiskSpaceError, match="Недостаточно места"):
        engine.generate("проверочный запрос")


def test_generation_selects_edit_or_mask_script(tmp_path, monkeypatch):
    engine = ImageEngine()
    engine.model_path = tmp_path / "anima.gguf"
    engine.text_path = tmp_path / "qwen.safetensors"
    engine.vae_path = tmp_path / "vae.safetensors"
    for path in (engine.model_path, engine.text_path, engine.vae_path):
        path.write_bytes(b"test")
    engine.runtime_dir = tmp_path / "runtime"
    cli = engine.runtime_dir / "sd-cli.exe"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(b"cli")
    monkeypatch.setattr(engine, "_find_cli", lambda: cli)
    monkeypatch.setattr(image_tools, "DATA_DIR", tmp_path / "workspace")
    monkeypatch.setattr(image_tools, "GENERATED_DIR", tmp_path / "generated")
    monkeypatch.setattr(image_tools, "ensure_data_dirs", lambda: (tmp_path / "workspace").mkdir(exist_ok=True))
    monkeypatch.setattr(image_tools, "require_available_memory", lambda *_a, **_k: None)
    monkeypatch.setattr(image_tools, "require_free_disk", lambda *_a, **_k: None)

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    for path in (source, mask):
        img = QImage(512, 512, QImage.Format.Format_RGB32)
        img.fill(0xFFFFFFFF)
        assert img.save(str(path), "PNG")
    captured = []
    def fake_run(args, **kwargs):
        script = Path(args[args.index("--script") + 1]).read_text(encoding="utf-8")
        captured.append(script)
        output_arg = next(a.split("=", 1)[1] for a in args if a.startswith("output_path="))
        output = Path(output_arg.replace("%05d", "00000"))
        output.parent.mkdir(parents=True, exist_ok=True)
        img = QImage(512, 512, QImage.Format.Format_RGB32)
        img.fill(0xFFFFFFFF)
        img.save(str(output), "PNG")
        class Completed:
            returncode = 0
            stdout = ""
            stderr = ""
        return Completed()
    monkeypatch.setattr(image_tools, "run_in_memory_limited_job", fake_run)

    engine.generate("Измени изображение", source_image=source, steps=8)
    engine.generate("Измени только выделенное", source_image=source, mask_image=mask, steps=8)
    assert "vae_encode" in captured[0]
    assert "tensor::lerp" in captured[1]
