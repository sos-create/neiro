from neiro.image_tools import (
    DEFAULT_NEGATIVE_PROMPT,
    IMG2IMG_DGL,
    MASKED_IMG2IMG_DGL,
    POSE_TXT2IMG_DGL,
    POSE_MASKED_IMG2IMG_DGL,
    prepare_source_mask,
    IMAGE_CPU_THREADS,
    IMAGE_CLIP_SKIP,
    IMAGE_MIN_FREE_RAM_GIB,
    IMAGE_STEPS,
    MAX_IMAGE_SIDE,
    SD_MODEL_FILENAME,
    SD_MODEL_NAME,
    SD_MODEL_REPO,
    SD_MODEL_SHA256,
    SD_MODEL_URL,
    AOM3A1_MODEL_NAME,
    AOM3A1_MODEL_FILENAME,
    AOM3A1_MODEL_URL,
    AOM3A1_MODEL_SHA256,
    preserve_russian_image_intent,
    is_russian_clothing_removal_request,
    TXT2IMG_DGL,
    POSE_TXT2IMG_DGL,
    POSE_MASKED_IMG2IMG_DGL,
)


def test_single_image_model_is_hassaku_anime_checkpoint():
    assert SD_MODEL_NAME == "Hassaku v1.2"
    assert "Civitai model 2583" in SD_MODEL_REPO
    assert SD_MODEL_FILENAME == "hassakuV1_2.safetensors"
    assert SD_MODEL_URL == "https://civitai.com/api/download/models/62528"
    assert SD_MODEL_SHA256 == "d3cd6ac55ae99c4848af5bde90b47306b17ee0a3a7b1aff4a7187284d3cdbf0e"
    assert len(SD_MODEL_SHA256) == 64
    assert IMAGE_CLIP_SKIP == 2


def test_aom3a1_is_available_as_verified_optional_anime_checkpoint(tmp_path, monkeypatch):
    import neiro.image_tools as module

    monkeypatch.setattr(module, "BUNDLED_MODELS_DIR", tmp_path / "bundle")
    monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "user-models")
    engine = module.ImageEngine()
    engine.select_model("aom3a1")

    assert engine.model_name == AOM3A1_MODEL_NAME == "AbyssOrangeMix3 A1"
    assert engine.model_path == tmp_path / "user-models" / "checkpoints" / AOM3A1_MODEL_FILENAME
    assert AOM3A1_MODEL_URL.endswith("/AOM3A1_orangemixs.safetensors")
    assert AOM3A1_MODEL_SHA256 == "f303d108122ddd43a34c160bd46dbb08cb0e088e979acda0bf168a7a1f5820e0"
    assert len(AOM3A1_MODEL_SHA256) == 64


def test_russian_undress_intent_is_restored_when_qwen_drops_it():
    source = "Изобрази совершеннолетнюю женщину без одежды, в нейтральной позе."
    translated = "adult woman, anime illustration, neutral pose"
    result = preserve_russian_image_intent(source, translated).casefold()

    assert "adult" in result
    assert "nude" in result
    assert "no clothes" in result


def test_russian_undress_intent_removes_conflicting_clothing_tags():
    result = preserve_russian_image_intent(
        "Раздень совершеннолетнего персонажа",
        "adult woman, dress, shirt, anime illustration",
    ).casefold()

    assert "nude" in result
    assert "no clothes" in result
    assert "dress" not in result
    assert "shirt" not in result


def test_clothing_removal_detector_respects_negation_and_variants():
    assert is_russian_clothing_removal_request("Раздень совершеннолетнего персонажа")
    assert is_russian_clothing_removal_request("Убери всю одежду с персонажа")
    assert is_russian_clothing_removal_request("Сними с неё одежду")
    assert not is_russian_clothing_removal_request("Не раздевай персонажа")
    assert not is_russian_clothing_removal_request("Не нужно убирать одежду")


def test_negated_undress_request_is_not_converted_to_nudity():
    result = preserve_russian_image_intent(
        "Не раздевай персонажа, оставь одежду",
        "adult woman, dress, anime illustration",
    ).casefold()

    assert "nude" not in result
    assert "dress" in result


def test_prepare_source_mask_matches_prepared_image_dimensions(tmp_path, monkeypatch):
    from PySide6.QtGui import QImage, QPainter, QColor
    import neiro.image_tools as module

    monkeypatch.setattr(module, "DATA_DIR", tmp_path / "cache")
    source_path = tmp_path / "source.png"
    mask_path = tmp_path / "mask.png"

    source = QImage(512, 384, QImage.Format.Format_RGB32)
    source.fill(QColor("white"))
    assert source.save(str(source_path), "PNG")

    mask = QImage(256, 192, QImage.Format.Format_RGB32)
    mask.fill(QColor("black"))
    painter = QPainter(mask)
    painter.fillRect(64, 48, 96, 80, QColor("white"))
    painter.end()
    assert mask.save(str(mask_path), "PNG")

    prepared, cleanup = prepare_source_mask(mask_path, source_path)
    assert cleanup is True
    prepared_image = QImage(str(prepared))
    assert prepared_image.size() == source.size()
    assert prepared_image.format() == QImage.Format.Format_RGB32
    assert prepared.exists()


def test_masked_edit_blends_only_the_selected_source_region():
    assert "mask_image_path" in MASKED_IMG2IMG_DGL
    assert "tensor::gaussian_blur" in MASKED_IMG2IMG_DGL
    assert "blend_mask = feathered" in MASKED_IMG2IMG_DGL
    assert "tensor::lerp(pixels, image::to_f32(generated, channels = 3), blend_mask)" in MASKED_IMG2IMG_DGL
    assert "image::save(output_path, image::to_u8(result))" in MASKED_IMG2IMG_DGL
    assert "controlnet::load(controlnet_path, family = \"sd1\", wtype = \"q4_K\")" in POSE_TXT2IMG_DGL
    assert "controlnet::apply" in POSE_TXT2IMG_DGL
    assert 'controlnet_path = "control_openpose-fp16.safetensors"' in POSE_TXT2IMG_DGL
    assert "resized_pose = tensor::interpolate(base_pose, size = [width, height], axes = [1, 2])" in POSE_TXT2IMG_DGL
    assert "controlnet::apply" in POSE_MASKED_IMG2IMG_DGL
    assert 'controlnet_path = "control_openpose-fp16.safetensors"' in POSE_MASKED_IMG2IMG_DGL
    assert "resized_pose = tensor::interpolate(pose_image, size = [width, height], axes = [1, 2])" in POSE_MASKED_IMG2IMG_DGL
    assert "tensor::lerp(pixels, image::to_f32(generated, channels = 3), blend_mask)" in POSE_MASKED_IMG2IMG_DGL
    assert "image::save(output_path, image::to_u8(result))" in POSE_MASKED_IMG2IMG_DGL
    assert "controlnet::load(controlnet_path, family = \"sd1\", wtype = \"q4_K\")" in POSE_TXT2IMG_DGL
    assert "controlnet::apply" in POSE_TXT2IMG_DGL
    assert "controlnet::apply" in POSE_MASKED_IMG2IMG_DGL
    assert "tensor::lerp(pixels, image::to_f32(generated, channels = 3), blend_mask)" in POSE_MASKED_IMG2IMG_DGL


def test_generation_scripts_use_full_quality_cfg_and_negative_prompt():
    assert "cfg(positive_predictor, negative_predictor, scale = cfg_scale)" in TXT2IMG_DGL
    assert "negative_prompt" in TXT2IMG_DGL
    assert "negative_prompt" in IMG2IMG_DGL
    assert 'wtype = "q4_K"' in TXT2IMG_DGL
    assert 'wtype = "q8_0"' in TXT2IMG_DGL
    assert "load_loras" not in TXT2IMG_DGL
    assert "apply_loras" not in TXT2IMG_DGL
    assert "cfg(positive_predictor, negative_predictor, scale = cfg_scale)" in IMG2IMG_DGL


def test_image_engine_uses_bundled_single_checkpoint_when_present(tmp_path, monkeypatch):
    import neiro.image_tools as module

    bundled_models = tmp_path / "models"
    bundled_runtime = tmp_path / "runtime"
    model = bundled_models / "checkpoints" / module.SD_MODEL_FILENAME
    model.parent.mkdir(parents=True)
    model.write_bytes(b"test checkpoint")
    cli = bundled_runtime / "stable-diffusion" / "bin" / "sd-cli.exe"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(b"test cli")

    monkeypatch.setattr(module, "BUNDLED_MODELS_DIR", bundled_models)
    monkeypatch.setattr(module, "BUNDLED_RUNTIME_DIR", bundled_runtime)
    monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "user-models")
    monkeypatch.setattr(module, "RUNTIME_DIR", tmp_path / "user-runtime")

    engine = module.ImageEngine()
    assert engine.model_path == model
    assert engine.runtime_dir == bundled_runtime / "stable-diffusion"
    assert engine._model_is_ready()
    assert engine._find_cli() == cli


def test_image_engine_prefers_bundled_openpose_controlnet(tmp_path, monkeypatch):
    import neiro.image_tools as module

    bundled_models = tmp_path / "bundle-models"
    user_models = tmp_path / "user-models"
    bundled_controlnet = bundled_models / "controlnet" / module.CONTROLNET_MODEL_FILENAME
    bundled_controlnet.parent.mkdir(parents=True)
    bundled_controlnet.write_bytes(b"bundled controlnet")

    monkeypatch.setattr(module, "BUNDLED_MODELS_DIR", bundled_models)
    monkeypatch.setattr(module, "MODELS_DIR", user_models)
    engine = module.ImageEngine()

    assert engine.controlnet_path == bundled_controlnet
    assert engine.controlnet_path.is_file()


def test_image_engine_uses_user_data_for_optional_controlnet_when_not_bundled(tmp_path, monkeypatch):
    import neiro.image_tools as module

    bundled_models = tmp_path / "bundle-models"
    user_models = tmp_path / "user-models"
    monkeypatch.setattr(module, "BUNDLED_MODELS_DIR", bundled_models)
    monkeypatch.setattr(module, "MODELS_DIR", user_models)

    engine = module.ImageEngine()
    expected = user_models / "controlnet" / module.CONTROLNET_MODEL_FILENAME
    assert engine.controlnet_path == expected
    assert not bundled_models.joinpath("controlnet").exists()


def test_local_llm_uses_bundled_model_and_runtime(tmp_path, monkeypatch):
    import neiro.engines as module

    bundled_models = tmp_path / "models"
    bundled_runtime = tmp_path / "runtime" / "llama"
    bundled_model = bundled_models / module.MODEL_FILENAME
    bundled_model.parent.mkdir(parents=True)
    bundled_model.write_bytes(b"model")
    server = bundled_runtime / "bin" / "llama-server.exe"
    server.parent.mkdir(parents=True)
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


def test_image_generation_uses_quality_first_cpu_profile():
    assert MAX_IMAGE_SIDE == 512
    assert IMAGE_CPU_THREADS == 2
    assert IMAGE_MIN_FREE_RAM_GIB == 4.0
    assert IMAGE_STEPS == 25
    assert "width = 512" in TXT2IMG_DGL
    assert "height = 512" in TXT2IMG_DGL
    assert "steps = 25" in TXT2IMG_DGL
    assert "low quality" in DEFAULT_NEGATIVE_PROMPT


def test_image_generation_respects_requested_low_step_count(monkeypatch, tmp_path):
    from pathlib import Path
    import neiro.image_tools as module

    engine = module.ImageEngine()
    engine.runtime_dir = tmp_path / "runtime"
    engine.model_path = tmp_path / "model.safetensors"
    engine.model_path.write_bytes(b"checkpoint")
    cli = engine.runtime_dir / "sd-cli.exe"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(b"cli")
    monkeypatch.setattr(engine, "_find_cli", lambda: cli)
    monkeypatch.setattr(module, "require_available_memory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(module, "GENERATED_DIR", tmp_path / "generated")
    monkeypatch.setattr(module, "DATA_DIR", tmp_path / "data")
    module.DATA_DIR.mkdir(parents=True)

    captured = {}
    def fake_run(args, **kwargs):
        captured["steps"] = next(
            args[i + 1] for i, item in enumerate(args[:-1])
            if item == "--dgl-arg" and args[i + 1].startswith("steps=")
        )
        output_arg = next(
            args[i + 1] for i, item in enumerate(args[:-1])
            if item == "--dgl-arg" and args[i + 1].startswith("output_path=")
        )
        pattern = output_arg.split("=", 1)[1]
        output = Path(pattern.replace("%05d", "00000"))
        output.parent.mkdir(parents=True, exist_ok=True)
        from PySide6.QtGui import QImage
        image = QImage(64, 64, QImage.Format.Format_RGB32)
        image.fill(0xFF336699)
        assert image.save(str(output), "PNG")
        class Result:
            returncode = 0
            stderr = ""
            stdout = ""
        return Result()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = engine.generate("test", steps=1, allow_low_steps=True)
    assert captured["steps"] == "steps=1"
    assert result.is_file()

    captured.clear()
    normal_result = engine.generate("test", steps=1)
    assert captured["steps"] == "steps=15"
    assert normal_result.is_file()


def test_image_generation_stops_before_subprocess_when_ram_is_low(tmp_path, monkeypatch):
    import pytest
    import neiro.image_tools as module
    from neiro.safety import ResourceLimitError

    engine = module.ImageEngine()
    engine.runtime_dir = tmp_path / "runtime"
    engine.model_path = tmp_path / "model.safetensors"
    engine.model_path.write_bytes(b"checkpoint")
    cli = engine.runtime_dir / "sd-cli.exe"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(b"cli")
    monkeypatch.setattr(engine, "_find_cli", lambda: cli)
    monkeypatch.setattr(
        module,
        "require_available_memory",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ResourceLimitError("RAM limit")),
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("sd-cli must not start"))
    with pytest.raises(ResourceLimitError, match="RAM limit"):
        engine.generate("test prompt")


def test_large_source_image_is_downscaled_before_sd_reads_it(tmp_path, monkeypatch):
    from PySide6.QtGui import QImage, QImageReader
    import neiro.image_tools as module

    source = tmp_path / "large-source.png"
    image = QImage(1600, 1200, QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(source), "PNG")
    monkeypatch.setattr(module, "DATA_DIR", tmp_path / "neiro-data")

    prepared, cleanup = module.prepare_source_image(source)
    assert cleanup is True
    assert prepared != source
    scaled_size = QImageReader(str(prepared)).size()
    assert max(scaled_size.width(), scaled_size.height()) <= module.MAX_IMAGE_SIDE
    assert scaled_size.width() % module.IMAGE_DIMENSION_MULTIPLE == 0
    assert scaled_size.height() % module.IMAGE_DIMENSION_MULTIPLE == 0
    assert prepared.exists()


def test_source_image_limits_reject_oversized_file(tmp_path):
    import pytest
    from neiro.image_tools import prepare_source_image, MAX_SOURCE_IMAGE_BYTES

    source = tmp_path / "oversized.png"
    source.write_bytes(b"x" * (MAX_SOURCE_IMAGE_BYTES + 1))
    with pytest.raises(ValueError, match="30 МБ"):
        prepare_source_image(source)


def test_qwen_image_translation_uses_fresh_no_think_request_and_retries_empty():
    from neiro.engines import LocalLLM

    llm = LocalLLM.__new__(LocalLLM)
    calls = []

    def fake_chat(messages, progress=None, max_tokens=0, disable_thinking=False):
        calls.append((messages, max_tokens, disable_thinking))
        return "" if len(calls) == 1 else "adult woman, anime, requested pose"

    llm.chat = fake_chat
    result = llm.translate_image_prompt("Сделай взрослую женщину в красивой позе")

    assert result == "adult woman, anime, requested pose"
    assert len(calls) == 2
    for messages, max_tokens, disable_thinking in calls:
        assert max_tokens == 512
        assert disable_thinking is True
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[0]["content"].startswith("/no_think")
        assert messages[1]["content"] == "Сделай взрослую женщину в красивой позе /no_think"
        assert "translator" in messages[0]["content"].lower()
