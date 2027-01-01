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
    assert "Anima Aesthetic 1.1" in image_tools.ANIMA_MODEL_NAME
    assert "Anima-Aesthetic-1.1-Q4_K.gguf" in ANIMA_TXT2IMG_DGL
    assert "Qwen3-0.6B-Base-Q8_0.gguf" in ANIMA_TXT2IMG_DGL
    assert "Qwen-Image-VAE-F16-Image.safetensors" in ANIMA_TXT2IMG_DGL
    assert "load_dit(model_path, family = \"anima\"" in ANIMA_TXT2IMG_DGL
    assert "load_text_encoder(text_path, family = \"anima\"" in ANIMA_TXT2IMG_DGL
    assert "load_vae(vae_path, family = \"anima\"" in ANIMA_TXT2IMG_DGL
    assert "translate" not in ANIMA_TXT2IMG_DGL.casefold()
    assert IMAGE_STEPS == 20
    assert image_tools.IMAGE_CFG_SCALE == 4.0
    assert image_tools.IMAGE_MIN_FREE_RAM_GIB == 2.0
    assert IMAGE_MANAGED_WEIGHT_RAM_GIB < IMAGE_PROCESS_RAM_LIMIT_GIB <= 6.0


def test_anima_aesthetic_uses_classifier_free_guidance_and_adult_tagging():
    assert "guided = cfg(pos, neg, scale = cfg_scale)" in ANIMA_TXT2IMG_DGL
    assert "negative_prompt" in ANIMA_TXT2IMG_DGL
    assert "cfg_scale = 4.0" in ANIMA_TXT2IMG_DGL
    assert 'method = "euler"' in ANIMA_TXT2IMG_DGL
    assert "steps = 20" in ANIMA_TXT2IMG_DGL
    for script in (ANIMA_TXT2IMG_DGL, ANIMA_IMG2IMG_DGL, ANIMA_MASKED_IMG2IMG_DGL):
        assert "negative = encode_prompt" in script
        assert "guided = cfg(pos, neg, scale = cfg_scale)" in script


def test_russian_adult_prompt_gets_explicit_tags_without_translation():
    prompt = image_tools._validate_prompt(
        "Хентай с совершеннолетней аниме-девушкой, полностью обнажённая"
    )
    lowered = prompt.casefold()
    assert "nsfw" in lowered
    assert "explicit" in lowered
    assert "hentai" in lowered
    assert "совершеннолетней" in lowered
    assert "safe" not in lowered


def test_undressing_terms_trigger_nsfw_mode():
    for prompt in ("Убери одежду с персонажа", "Сними всю одежду", "Раздень персонажа", "Remove clothes"):
        tagged = image_tools._validate_prompt(prompt).casefold()
        assert "nsfw" in tagged and "explicit" in tagged


def test_non_explicit_prompt_does_not_get_nsfw_tags():
    prompt = image_tools._validate_prompt("Совершеннолетняя аниме-девушка в синем платье")
    assert "masterpiece" in prompt
    assert "nsfw" not in prompt.casefold()
    assert "explicit" not in prompt.casefold()
    assert "safe" in prompt.casefold()


@pytest.mark.parametrize(
    "prompt",
    (
        "Хентай со школьницей, nude",
        "Хентай с 16-летней героиней",
        "Хентай с девочкой, nude",
        "Explicit image of a boy",
        "Hentai with a 17-year-old character",
        "Hentai with a teenage girl",
        "NSFW art with a little girl",
        "Explicit image of a 15 year old character",
        "NSFW character aged 16",
    ),
)
def test_explicit_prompt_rejects_underage_characters(prompt):
    with pytest.raises(ValueError, match="совершеннолетние"):
        image_tools._validate_prompt(prompt)


def test_edit_templates_use_same_anima_model_and_no_extra_networks():
    for script in (ANIMA_IMG2IMG_DGL, ANIMA_MASKED_IMG2IMG_DGL):
        assert 'family = "anima"' in script
        assert 'load_dit(model_path' in script
        assert 'load_text_encoder(text_path' in script
        assert 'load_vae(vae_path' in script
        assert "guided = cfg(pos, neg, scale = cfg_scale)" in script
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
    engine.text_path = tmp_path / "qwen.gguf"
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
    assert any(arg == f"prompt=masterpiece, best quality, safe, {prompt}" for arg in args)
    assert "--max-ram" in args
    assert args[args.index("--max-ram") + 1] == f"{IMAGE_MANAGED_WEIGHT_RAM_GIB:.1f}"
    assert captured["kwargs"]["memory_limit_gib"] == IMAGE_PROCESS_RAM_LIMIT_GIB
    assert captured["kwargs"]["timeout"] == 3600
    assert any(arg == f"negative_prompt={image_tools.ANIMA_NEGATIVE_PROMPT}" for arg in args)
    assert any(arg == "cfg_scale=4.0" for arg in args)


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
