from neiro.image_tools import (
    IMG2IMG_DGL,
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
    assert "lora_path" in TXT2IMG_DGL


def test_image_to_image_script_uses_same_lcm_profile():
    assert "input_image_path" in IMG2IMG_DGL
    assert "slice_sigmas_by_strength" in IMG2IMG_DGL
    assert 'method = "lcm"' in IMG2IMG_DGL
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
