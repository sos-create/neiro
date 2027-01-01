import numpy as np
from PySide6.QtGui import QImage, QColor

from neiro.vision import (
    CLOTHING_LABELS,
    ClothingParser,
    clothing_labels_to_mask,
    person_labels_to_edit_mask,
)
from neiro.pose import (
    CONTROLNET_MODEL_FILENAME,
    CONTROLNET_MODEL_SHA256,
    CONTROLNET_MODEL_URL,
    POSE_PRESETS,
    is_pose_change_request,
    render_openpose_map,
    select_pose_preset,
    pose_prompt_tags,
)


def test_clothing_parser_preprocess_matches_rgb_image_processor():
    image = QImage(320, 180, QImage.Format.Format_RGB32)
    image.fill(QColor(255, 0, 0))
    tensor = ClothingParser._preprocess(image)

    assert tensor.shape == (1, 3, 512, 512)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()
    assert np.isclose(tensor[0, 0, 0, 0], (1.0 - 0.406) / 0.225, atol=1e-4)
    assert np.isclose(tensor[0, 1, 0, 0], (0.0 - 0.456) / 0.224, atol=1e-4)
    assert np.isclose(tensor[0, 2, 0, 0], (0.0 - 0.485) / 0.229, atol=1e-4)


def test_clothing_mask_selects_garments_but_excludes_hair_face_and_background():
    labels = np.zeros((32, 32), dtype=np.uint8)
    labels[3:10, 3:10] = 4       # upper clothes
    labels[10:16, 3:10] = 7     # dress
    labels[16:22, 3:10] = 11    # face
    labels[16:22, 10:17] = 2    # hair
    mask = clothing_labels_to_mask(labels, dilation=0)

    assert mask[5, 5] == 1
    assert mask[12, 5] == 1
    assert mask[18, 5] == 0
    assert mask[18, 12] == 0
    assert mask[29, 29] == 0
    assert {4, 5, 6, 7, 8, 9, 10, 16, 17}.issubset(CLOTHING_LABELS)
    assert not ({0, 2, 11, 12, 13, 14, 15} & CLOTHING_LABELS)


def test_person_mask_is_local_to_garments_and_limbs_and_keeps_face_excluded():
    labels = np.zeros((64, 64), dtype=np.uint8)
    labels[20:40, 25:35] = 4       # clothes
    labels[15:20, 25:35] = 12      # arms/limbs
    labels[8:14, 25:35] = 11      # face
    labels[2:8, 25:35] = 2        # hair
    mask = person_labels_to_edit_mask(labels, padding_ratio=0.2)

    assert mask[25, 30] == 1
    assert mask[16, 30] == 1
    assert mask[10, 30] == 0
    assert mask[5, 30] == 0
    assert mask[2, 2] == 0


def test_pose_prompt_selects_sensual_preset_and_over_shoulder():
    text = "Сделай естественную красивую сексуальную позу"
    assert is_pose_change_request(text)
    assert select_pose_preset(text) == "sensual_standing"
    assert "adult" in pose_prompt_tags("sensual_standing")

    assert select_pose_preset("Повернись и посмотри через плечо") == "over_shoulder"
    assert select_pose_preset("Сгенерируй обычный портрет") is None


def test_all_openpose_presets_render_valid_512_maps():
    assert len(POSE_PRESETS) >= 5
    for preset, _label in POSE_PRESETS:
        image = render_openpose_map(preset)
        assert not image.isNull()
        assert image.size() == QImage(512, 512, QImage.Format.Format_RGB32).size()
        assert image.pixelColor(261, 102) != QColor("black")


def test_openpose_checkpoint_matches_stable_diffusion_cpp_expected_format():
    assert CONTROLNET_MODEL_FILENAME == "control_openpose-fp16.safetensors"
    assert CONTROLNET_MODEL_SHA256 == "337a30c5636697704370bd2413b43cebf1937abcdccc96f3525018ad5c220702"
    assert CONTROLNET_MODEL_URL.endswith(
        "/653355c3815dfe0a3749d591a62c06cc3407c079/control_openpose-fp16.safetensors"
    )
