from neiro.image_tools import (
    IMG2IMG_DGL,
    LCM_LORA_SHA256,
    SD_MODEL_REPO,
    TXT2IMG_DGL,
)


def test_image_profile_uses_uncensored_sd15_and_pinned_lcm():
    assert SD_MODEL_REPO == "Umranz/SD1.5-Uncensored-Photoreal"
    assert len(LCM_LORA_SHA256) == 64
    assert "wtype = \"q4_K\"" in TXT2IMG_DGL
    assert "wtype = \"q8_0\"" in TXT2IMG_DGL
    assert 'method = "lcm"' in TXT2IMG_DGL
    assert 'scheduler = "lcm"' in TXT2IMG_DGL
    assert "lora_path" in TXT2IMG_DGL


def test_image_to_image_script_uses_same_lcm_profile():
    assert "input_image_path" in IMG2IMG_DGL
    assert "slice_sigmas_by_strength" in IMG2IMG_DGL
    assert 'method = "lcm"' in IMG2IMG_DGL
    assert "lora_path" in IMG2IMG_DGL
