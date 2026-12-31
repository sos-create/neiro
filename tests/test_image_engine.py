from neiro.image_tools import (
    IMG2IMG_DGL,
    IMAGE_CPU_THREADS,
    IMAGE_MIN_FREE_RAM_GIB,
    MAX_IMAGE_SIDE,
    LCM_LORA_SHA256,
    SD_MODEL_REPO,
    TXT2IMG_DGL,
)


def test_image_profile_uses_uncensored_sd15_and_pinned_lcm():
    assert SD_MODEL_REPO == "Umranz/SD1.5-Uncensored-Photoreal"
    assert len(LCM_LORA_SHA256) == 64
    assert 'wtype = "q4_K"' in TXT2IMG_DGL
    assert 'wtype = "q8_0"' in TXT2IMG_DGL
    assert 'method = "lcm"' in TXT2IMG_DGL
    assert 'scheduler = "lcm"' in TXT2IMG_DGL
    assert "model = if use_lcm {" in TXT2IMG_DGL
    assert "load_loras([lora_path])" in TXT2IMG_DGL
    assert "apply_loras(base_model, loras, weights = [1.0])" in TXT2IMG_DGL
    assert "lora_path" in TXT2IMG_DGL
    assert "model = if use_lcm {" not in TXT2IMG_DGL.split("fn main()", 1)[1].split("positive =", 1)[0].replace("model = if use_lcm {", "")


def test_image_to_image_script_uses_same_lcm_profile():
    assert "input_image_path" in IMG2IMG_DGL
    assert "slice_sigmas_by_strength" in IMG2IMG_DGL
    assert 'method = "lcm"' in IMG2IMG_DGL
    assert "model = if use_lcm {" in IMG2IMG_DGL
    assert "load_loras([lora_path])" in IMG2IMG_DGL
    assert "apply_loras(base_model, loras, weights = [1.0])" in IMG2IMG_DGL
    assert "lora_path" in IMG2IMG_DGL


def test_image_engine_uses_bundled_assets_when_present(tmp_path, monkeypatch):
    import neiro.image_tools as module

    bundled_models = tmp_path / "models"
    bundled_runtime = tmp_path / "runtime"
    model_dir = bundled_models / module.SD_MODEL_DIRNAME
    for relative in module.SD_REQUIRED_FILES:
        target = model_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test")
    lora = bundled_models / "loras" / module.LCM_LORA_FILENAME
    lora.parent.mkdir(parents=True, exist_ok=True)
    lora.write_bytes(b"test")
    cli = bundled_runtime / "stable-diffusion" / "bin" / "sd-cli.exe"
    cli.parent.mkdir(parents=True, exist_ok=True)
    cli.write_bytes(b"test")

    monkeypatch.setattr(module, "BUNDLED_MODELS_DIR", bundled_models)
    monkeypatch.setattr(module, "BUNDLED_RUNTIME_DIR", bundled_runtime)
    monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "user-models")
    monkeypatch.setattr(module, "RUNTIME_DIR", tmp_path / "user-runtime")
    monkeypatch.setattr(module, "LCM_LORA_PATH", tmp_path / "user-models" / "loras" / module.LCM_LORA_FILENAME)

    engine = module.ImageEngine()
    assert engine.model_path == model_dir
    assert engine.runtime_dir == bundled_runtime / "stable-diffusion"
    assert engine.lcm_lora_path == lora
    assert engine._model_is_ready()
    assert engine._find_cli() == cli


def test_local_llm_uses_bundled_model_and_runtime(tmp_path, monkeypatch):
    import neiro.engines as module

    bundled_models = tmp_path / "models"
    bundled_runtime = tmp_path / "runtime" / "llama"
    bundled_model = bundled_models / module.MODEL_FILENAME
    bundled_model.parent.mkdir(parents=True, exist_ok=True)
    bundled_model.write_bytes(b"model")
    server = bundled_runtime / "bin" / "llama-server.exe"
    server.parent.mkdir(parents=True, exist_ok=True)
    server.write_bytes(b"runtime")

    monkeypatch.setattr(module, "BUNDLED_MODELS_DIR", bundled_models)
    monkeypatch.setattr(module, "BUNDLED_RUNTIME_DIR", tmp_path / "runtime")
    monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "user-models")
    monkeypatch.setattr(module, "RUNTIME_DIR", tmp_path / "user-runtime")
    monkeypatch.setattr(module, "DATA_DIR", tmp_path / "user-data")

    llm = module.LocalLLM()
    assert llm.default_model_path == bundled_model
    assert llm.model_path == bundled_model
    assert llm.runtime_path == bundled_runtime
    assert llm._find_server() == server
    assert llm.ready



def test_image_generation_uses_low_ram_dimensions_and_thread_limits():
    assert MAX_IMAGE_SIDE == 384
    assert IMAGE_CPU_THREADS == 2
    assert IMAGE_MIN_FREE_RAM_GIB == 4.0
    assert "width = 384" in TXT2IMG_DGL
    assert "height = 384" in TXT2IMG_DGL
    assert "scale = math::min(384 / source_width, 384 / source_height)" in IMG2IMG_DGL
    assert "math::floor(source_width * scale / 64 + 0.5) * 64" in IMG2IMG_DGL


def test_image_generation_stops_before_subprocess_when_ram_is_low(tmp_path, monkeypatch):
    import pytest
    import neiro.image_tools as module
    from neiro.safety import ResourceLimitError

    engine = module.ImageEngine()
    engine.runtime_dir = tmp_path / "runtime"
    engine.model_path = tmp_path / "model"
    engine.custom_model = engine.model_path
    engine.model_path.write_bytes(b"checkpoint")
    cli = engine.runtime_dir / "sd-cli.exe"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(b"cli")
    monkeypatch.setattr(engine, "_find_cli", lambda: cli)
    monkeypatch.setattr(
        module, "require_available_memory",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ResourceLimitError("RAM limit")),
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("sd-cli must not start"))
    with pytest.raises(ResourceLimitError, match="RAM limit"):
        engine.generate("test prompt")



def test_large_source_image_is_downscaled_before_sd_reads_it(tmp_path, monkeypatch):
    from PySide6.QtGui import QImage
    from neiro.image_tools import prepare_source_image
    import neiro.image_tools as module

    source = tmp_path / "large-source.png"
    image = QImage(1600, 1200, QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(source), "PNG")
    monkeypatch.setattr(module, "DATA_DIR", tmp_path / "neiro-data")

    prepared, cleanup = prepare_source_image(source)
    assert cleanup is True
    assert prepared != source
    from PySide6.QtGui import QImageReader
    scaled_size = QImageReader(str(prepared)).size()
    assert max(scaled_size.width(), scaled_size.height()) <= module.MAX_IMAGE_SIDE
    assert prepared.exists()


def test_source_image_limits_reject_oversized_file(tmp_path):
    import pytest
    from neiro.image_tools import prepare_source_image, MAX_SOURCE_IMAGE_BYTES

    source = tmp_path / "oversized.png"
    source.write_bytes(b"x" * (MAX_SOURCE_IMAGE_BYTES + 1))
    with pytest.raises(ValueError, match="30 МБ"):
        prepare_source_image(source)
