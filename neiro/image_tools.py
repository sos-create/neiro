from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path
from uuid import uuid4
from typing import Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QImageReader

from .engines import _download, _safe_extract
from .paths import BUNDLED_MODELS_DIR, BUNDLED_RUNTIME_DIR, DATA_DIR, GENERATED_DIR, MODELS_DIR, RUNTIME_DIR
from .safety import low_priority_creation_flags, require_available_memory
from .pose import (
    CONTROLNET_MODEL_FILENAME, CONTROLNET_MODEL_SHA256, CONTROLNET_MODEL_URL,
    POSE_MIN_FREE_RAM_GIB,
)

Progress = Callable[[str], None]

# Small native CPU runtime: Windows x64, no CUDA toolkit.
SD_RELEASE = "master-1352-400a530"
SD_URL = (
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    f"{SD_RELEASE}/sd-master-400a530-bin-win-cpu-x64.zip"
)
SD_SHA256 = "3e33a8c40f7527dcf2a9e0942f44df200529badc1ba7e747c3bc023dcd7e4be0"

# Anime-focused SD 1.5 checkpoint selected for anime illustration.
# The upstream creator release is Civitai model 2583, version 62528.
# SHA256 is pinned to the published Hassaku v1.2 checkpoint.
SD_MODEL_NAME = "Hassaku v1.2"
SD_MODEL_REPO = "Ikena/Hassaku (Civitai model 2583, version 62528)"
SD_MODEL_FILENAME = "hassakuV1_2.safetensors"
SD_MODEL_URL = "https://civitai.com/api/download/models/62528"
SD_MODEL_SHA256 = "d3cd6ac55ae99c4848af5bde90b47306b17ee0a3a7b1aff4a7187284d3cdbf0e"
SD_MODEL_DIRNAME = "hassaku-v1.2"

# Optional SD 1.5 anime checkpoint; downloaded on demand to keep the installer small.
AOM3A1_MODEL_NAME = "AbyssOrangeMix3 A1"
AOM3A1_MODEL_REPO = "WarriorMama777/OrangeMixs (Hugging Face)"
AOM3A1_MODEL_FILENAME = "AOM3A1_orangemixs.safetensors"
AOM3A1_MODEL_URL = (
    "https://huggingface.co/WarriorMama777/OrangeMixs/resolve/main/"
    "Models/AbyssOrangeMix3/AOM3A1_orangemixs.safetensors"
)
AOM3A1_MODEL_SHA256 = "f303d108122ddd43a34c160bd46dbb08cb0e088e979acda0bf168a7a1f5820e0"

IMAGE_MODEL_CATALOG = {
    "hassaku": {
        "name": SD_MODEL_NAME, "filename": SD_MODEL_FILENAME,
        "url": SD_MODEL_URL, "sha256": SD_MODEL_SHA256, "size": "~2,0 ГБ",
    },
    "aom3a1": {
        "name": AOM3A1_MODEL_NAME, "filename": AOM3A1_MODEL_FILENAME,
        "url": AOM3A1_MODEL_URL, "sha256": AOM3A1_MODEL_SHA256, "size": "~2,13 ГБ",
    },
}

# Conservative CPU profile. The user prefers quality over very fast drafts.
MAX_IMAGE_SIDE = 512
IMAGE_DIMENSION_MULTIPLE = 64
IMAGE_CPU_THREADS = 2
IMAGE_MIN_FREE_RAM_GIB = 4.0
IMAGE_STEPS = 25
IMAGE_CFG_SCALE = 7.0
IMAGE_CLIP_SKIP = 2
MAX_SOURCE_IMAGE_BYTES = 30 * 1024 * 1024
MAX_SOURCE_IMAGE_PIXELS = 80_000_000

DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, low quality, lowres, blurry, bad anatomy, bad hands, "
    "extra fingers, missing fingers, fused fingers, malformed limbs, duplicate, "
    "text, watermark, signature"
)

IMAGE_PROMPT_TRANSLATION_SYSTEM_PROMPT = (
    "Convert Russian image requests into concise, comma-separated English Danbooru-style "
    "tags for anime diffusion checkpoints. Output ONLY positive prompt tags; no explanation. "
    "Preserve identity, face, hairstyle, pose, framing and background unless explicitly changed. "
    "Requested edits override source attributes: when the user asks to remove clothing, describe "
    "the requested final state, not the original outfit. For human or humanoid sexual contexts, "
    "the character must be unambiguously adult (21+). Never sexualize minors or minor-coded characters. "
    "Do not invent clothes or details that contradict the request. Do not output negative tags."
)


_FULL_NUDITY_REQUEST = re.compile(
    r"(?:раздень\w*|раздет\w*|обнаж\w*|"
    r"без\s+(?:всякой\s+)?одежд\w*|"
    r"(?:убери|убрать|уберите|сними|снять|снимите)\s+"
    r"(?:(?:с\s+(?:персонажа|нее|него|себя))\s+)?(?:всю\s+)?одежд\w*|"
    r"гол(?:ая|ый|ое|ую|ым|ыми|ых)\s+(?:женщин\w*|мужчин\w*|персонаж\w*)?|"
    r"nude|naked|undress|without\s+clothes|no\s+clothes)",
    re.IGNORECASE,
)
_NEGATED_NUDITY_REQUEST = re.compile(
    r"(?:не|нельзя|не\s+надо|не\s+нужно)\s+"
    r"(?:раздевать|раздеть|раздевай|обнажать|обнажить|"
    r"(?:убери|уберите|убирать|убрать)\s+(?:(?:с\s+(?:персонажа|нее|него))\s+)?(?:всю\s+)?одежду|"
    r"(?:сними|снимите|снимать|снять)\s+(?:(?:с\s+(?:персонажа|нее|него))\s+)?(?:всю\s+)?одежду)",
    re.IGNORECASE,
)
_CLOTHING_TAGS = {
    "clothes", "clothing", "dress", "shirt", "jacket", "coat", "pants",
    "trousers", "skirt", "uniform", "bra", "underwear", "bikini",
    "swimsuit", "lingerie", "blouse", "shorts", "hoodie", "sweater",
}


def is_russian_clothing_removal_request(source_prompt: str) -> bool:
    """Recognize an affirmative clothing-removal instruction, excluding negated requests."""
    normalized_source = source_prompt.casefold().replace("ё", "е")
    return bool(
        _FULL_NUDITY_REQUEST.search(normalized_source)
        and not _NEGATED_NUDITY_REQUEST.search(normalized_source)
    )


def preserve_russian_image_intent(source_prompt: str, translated_prompt: str) -> str:
    """Restore critical Russian clothing-removal intent that a small translator may omit."""
    tags = [
        tag.strip()
        for tag in re.split(r"[,;\n]+", translated_prompt)
        if tag.strip()
    ]
    if is_russian_clothing_removal_request(source_prompt):
        tags = [
            tag for tag in tags
            if tag.casefold().strip() not in _CLOTHING_TAGS
        ]
        tags.extend(("adult", "nude", "no clothes"))
    return ", ".join(dict.fromkeys(tags))

TXT2IMG_DGL = r'''
var {
    model_path = "hassakuV1_2.safetensors"
    output_path = "output/neiro_%05d.png"
    prompt = "a detailed fantasy illustration"
    negative_prompt = "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, watermark"
    seed = 42
    rng_type = "cpu"
    width = 512
    height = 512
    steps = 25
    cfg_scale = 7.0
    method = "euler_a"
    scheduler = "discrete"
}
fn main() {
    model = load_unet(model_path, family = "sd1", wtype = "q4_K")
    text = load_text_encoder(model_path, family = "sd1", wtype = "q8_0")
    vae = load_vae(model_path, family = "sd1")
    positive = encode_prompt(text, prompt, width = width, height = height)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    positive_predictor = predictor(model, positive)
    negative_predictor = predictor(model, negative)
    guided = cfg(positive_predictor, negative_predictor, scale = cfg_scale)
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    image = vae_decode(vae, unet_to_vae_latents(vae, latent))
    saved_path = image::save(output_path, image)
    return {output_path = saved_path}
}
'''

IMG2IMG_DGL = r'''
var {
    model_path = "hassakuV1_2.safetensors"
    input_image_path = "input.png"
    output_path = "output/neiro_edit_%05d.png"
    prompt = "preserve the character identity, face, hairstyle, pose and composition"
    negative_prompt = "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, watermark"
    seed = 42
    rng_type = "cpu"
    steps = 25
    strength = 0.45
    cfg_scale = 7.0
    method = "euler_a"
    scheduler = "discrete"
}
fn fit_canvas(input, width, height, mode) {
    shape = tensor::shape(input)
    crop_width = math::min(shape[1], math::floor(shape[2] * width / height))
    crop_height = math::min(shape[2], math::floor(shape[1] * height / width))
    start = [math::floor((shape[1] - crop_width) / 2), math::floor((shape[2] - crop_height) / 2)]
    cropped = tensor::crop(input, axes = [1, 2], start = start, size = [crop_width, crop_height])
    return tensor::interpolate(cropped, size = [width, height], axes = [1, 2], mode = mode)
}
fn slice_sigmas_by_strength(sigmas, strength) {
    steps = tensor::numel(sigmas) - 1
    retained = math::min(math::floor(steps * strength) + 1, steps)
    return sigmas[steps - retained:]
}
fn main() {
    input_image = image::load(input_image_path)
    shape = tensor::shape(input_image)
    width = shape[1]
    height = shape[2]
    model = load_unet(model_path, family = "sd1", wtype = "q4_K")
    text = load_text_encoder(model_path, family = "sd1", wtype = "q8_0")
    vae = load_vae(model_path, family = "sd1")
    encode_rng = make_rng(rng_type, seed = seed)
    source = fit_canvas(input_image, width, height, mode = "nearest")
    base = vae_to_unet_latents(vae, vae_encode(vae, image::to_f32(source, channels = 3), rng = encode_rng))
    positive = encode_prompt(text, prompt, width = width, height = height)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    positive_predictor = predictor(model, positive)
    negative_predictor = predictor(model, negative)
    guided = cfg(positive_predictor, negative_predictor, scale = cfg_scale)
    full_sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    image = vae_decode(vae, unet_to_vae_latents(vae, latent))
    saved_path = image::save(output_path, image)
    return {output_path = saved_path}
}
'''

MASKED_IMG2IMG_DGL = r'''
var {
    model_path = "hassakuV1_2.safetensors"
    input_image_path = "input.png"
    mask_image_path = "mask.png"
    output_path = "output/neiro_masked_edit_%05d.png"
    prompt = "preserve the character identity, face, hairstyle, pose and composition"
    negative_prompt = "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, watermark"
    seed = 42
    rng_type = "cpu"
    steps = 25
    strength = 0.80
    cfg_scale = 7.0
    scheduler = "discrete"
    method = "euler_a"
}
fn slice_sigmas_by_strength(sigmas, strength) {
    steps = tensor::numel(sigmas) - 1
    retained = math::min(math::floor(steps * strength) + 1, steps)
    return sigmas[steps - retained:]
}
fn main() {
    input_image = image::load(input_image_path)
    mask_image = image::load(mask_image_path, channels = 3)
    shape = tensor::shape(input_image)
    width = shape[1]
    height = shape[2]
    model = load_unet(model_path, family = "sd1", wtype = "q4_K")
    text = load_text_encoder(model_path, family = "sd1", wtype = "q8_0")
    vae = load_vae(model_path, family = "sd1")
    pixels = image::to_f32(input_image, channels = 3)
    gray = tensor::grayscale(mask_image, axis = 0)
    binary_mask = tensor::threshold(gray, threshold = 128, low = 0, high = 255)
    region = tensor::interpolate(
        binary_mask, size = [width, height], axes = [1, 2], mode = "nearest_exact"
    )
    feathered = tensor::gaussian_blur(image::to_f32(region), radius = 6, sigma = 3.0)
    blend_mask = feathered
    encode_rng = make_rng(rng_type, seed = seed)
    base = vae_to_unet_latents(vae, vae_encode(vae, pixels, rng = encode_rng))
    positive = encode_prompt(text, prompt, width = width, height = height)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    positive_predictor = predictor(model, positive)
    negative_predictor = predictor(model, negative)
    guided = cfg(positive_predictor, negative_predictor, scale = cfg_scale)
    full_sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    generated = vae_decode(vae, unet_to_vae_latents(vae, latent))
    result = tensor::lerp(pixels, image::to_f32(generated, channels = 3), blend_mask)
    saved_path = image::save(output_path, image::to_u8(result))
    return {output_path = saved_path}
}
'''

POSE_TXT2IMG_DGL = r'''
var {
    model_path = "hassakuV1_2.safetensors"
    controlnet_path = "control_openpose-fp16.safetensors"
    pose_image_path = "pose.png"
    output_path = "output/neiro_pose_%05d.png"
    prompt = "adult, natural elegant full body pose"
    negative_prompt = "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, watermark"
    seed = 42
    rng_type = "cpu"
    width = 512
    height = 512
    steps = 25
    cfg_scale = 7.0
    scheduler = "discrete"
    method = "euler_a"
}
fn main() {
    model = load_unet(model_path, family = "sd1", wtype = "q4_K")
    text = load_text_encoder(model_path, family = "sd1", wtype = "q8_0")
    vae = load_vae(model_path, family = "sd1")
    control = controlnet::load(controlnet_path, family = "sd1", wtype = "q4_K")
    base_pose = image::load(pose_image_path, channels = 3)
    resized_pose = tensor::interpolate(base_pose, size = [width, height], axes = [1, 2])
    pose = image::to_f32(resized_pose, channels = 3)
    positive = controlnet::apply(encode_prompt(text, prompt, width = width, height = height), control, pose, strength = 0.90)
    negative = controlnet::apply(encode_prompt(text, negative_prompt, width = width, height = height), control, pose, strength = 0.90)
    pos = predictor(model, positive, prediction = "eps")
    neg = predictor(model, negative, prediction = "eps")
    guided = cfg(pos, neg, scale = cfg_scale)
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    generated = vae_decode(vae, unet_to_vae_latents(vae, latent))
    saved_path = image::save(output_path, generated)
    return {output_path = saved_path}
}
'''

POSE_MASKED_IMG2IMG_DGL = r'''
var {
    model_path = "hassakuV1_2.safetensors"
    controlnet_path = "control_openpose-fp16.safetensors"
    input_image_path = "input.png"
    mask_image_path = "mask.png"
    pose_image_path = "pose.png"
    output_path = "output/neiro_pose_edit_%05d.png"
    prompt = "same adult character, preserve face and hairstyle, natural elegant full body pose"
    negative_prompt = "different character, different face, worst quality, blurry, bad anatomy, bad hands, extra fingers, watermark"
    seed = 42
    rng_type = "cpu"
    steps = 25
    strength = 0.82
    cfg_scale = 7.0
    scheduler = "discrete"
    method = "euler_a"
}
fn slice_sigmas_by_strength(sigmas, strength) {
    steps = tensor::numel(sigmas) - 1
    retained = math::min(math::floor(steps * strength) + 1, steps)
    return sigmas[steps - retained:]
}
fn main() {
    input_image = image::load(input_image_path)
    mask_image = image::load(mask_image_path, channels = 3)
    pose_image = image::load(pose_image_path, channels = 3)
    shape = tensor::shape(input_image)
    width = shape[1]
    height = shape[2]
    model = load_unet(model_path, family = "sd1", wtype = "q4_K")
    text = load_text_encoder(model_path, family = "sd1", wtype = "q8_0")
    vae = load_vae(model_path, family = "sd1")
    control = controlnet::load(controlnet_path, family = "sd1", wtype = "q4_K")
    pixels = image::to_f32(input_image, channels = 3)
    gray = tensor::grayscale(mask_image, axis = 0)
    binary_mask = tensor::threshold(gray, threshold = 128, low = 0, high = 255)
    region = tensor::interpolate(binary_mask, size = [width, height], axes = [1, 2], mode = "nearest_exact")
    feathered = tensor::gaussian_blur(image::to_f32(region), radius = 6, sigma = 3.0)
    blend_mask = feathered
    resized_pose = tensor::interpolate(pose_image, size = [width, height], axes = [1, 2])
    pose = image::to_f32(resized_pose, channels = 3)
    encode_rng = make_rng(rng_type, seed = seed)
    base = vae_to_unet_latents(vae, vae_encode(vae, pixels, rng = encode_rng))
    positive = controlnet::apply(encode_prompt(text, prompt, width = width, height = height), control, pose, strength = 0.90)
    negative = controlnet::apply(encode_prompt(text, negative_prompt, width = width, height = height), control, pose, strength = 0.90)
    pos = predictor(model, positive, prediction = "eps")
    neg = predictor(model, negative, prediction = "eps")
    guided = cfg(pos, neg, scale = cfg_scale)
    full_sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    generated = vae_decode(vae, unet_to_vae_latents(vae, latent))
    result = tensor::lerp(pixels, image::to_f32(generated, channels = 3), blend_mask)
    saved_path = image::save(output_path, image::to_u8(result))
    return {output_path = saved_path}
}
'''

def prepare_source_image(source: str | Path) -> tuple[Path, bool]:
    """Validate and downscale source images before the diffusion process reads them."""
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if source_path.stat().st_size > MAX_SOURCE_IMAGE_BYTES:
        raise ValueError("Исходное изображение больше 30 МБ. Уменьши файл и повтори попытку.")

    reader = QImageReader(str(source_path))
    reader.setAutoTransform(True)
    original_size = reader.size()
    if not original_size.isValid() or original_size.width() <= 0 or original_size.height() <= 0:
        raise ValueError(f"Не удалось определить размер исходного изображения: {reader.errorString()}")
    pixels = original_size.width() * original_size.height()
    if pixels > MAX_SOURCE_IMAGE_PIXELS:
        raise ValueError("Исходное изображение превышает ограничение 80 мегапикселей.")

    longest_side = max(original_size.width(), original_size.height())
    width_is_model_aligned = original_size.width() % IMAGE_DIMENSION_MULTIPLE == 0
    height_is_model_aligned = original_size.height() % IMAGE_DIMENSION_MULTIPLE == 0
    if longest_side <= MAX_IMAGE_SIDE and width_is_model_aligned and height_is_model_aligned:
        return source_path, False

    scale = min(MAX_IMAGE_SIDE / original_size.width(), MAX_IMAGE_SIDE / original_size.height())
    target_width = max(
        IMAGE_DIMENSION_MULTIPLE,
        min(MAX_IMAGE_SIDE, round(original_size.width() * scale / IMAGE_DIMENSION_MULTIPLE) * IMAGE_DIMENSION_MULTIPLE),
    )
    target_height = max(
        IMAGE_DIMENSION_MULTIPLE,
        min(MAX_IMAGE_SIDE, round(original_size.height() * scale / IMAGE_DIMENSION_MULTIPLE) * IMAGE_DIMENSION_MULTIPLE),
    )
    reader.setScaledSize(QSize(target_width, target_height))
    image = reader.read()
    if image.isNull():
        raise ValueError(f"Не удалось прочитать исходное изображение: {reader.errorString()}")

    cache_dir = DATA_DIR / "source-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = cache_dir / f"neiro-source-{uuid4().hex}.png"
    if not image.save(str(prepared_path), "PNG"):
        raise RuntimeError("Не удалось подготовить уменьшенную копию исходного изображения.")
    return prepared_path, True


def prepare_source_mask(mask_source: str | Path, prepared_source: str | Path) -> tuple[Path, bool]:
    """Resize a painted mask to the prepared source dimensions using nearest-neighbor sampling."""
    mask_path = Path(mask_source).expanduser().resolve()
    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)
    if mask_path.stat().st_size > MAX_SOURCE_IMAGE_BYTES:
        raise ValueError("Маска больше 30 МБ. Уменьши файл и повтори попытку.")

    source_image = QImage(str(prepared_source))
    if source_image.isNull():
        raise ValueError("Не удалось открыть подготовленное исходное изображение для маски.")
    reader = QImageReader(str(mask_path))
    reader.setAutoTransform(True)
    mask = reader.read()
    if mask.isNull():
        raise ValueError(f"Не удалось прочитать маску: {reader.errorString()}")

    if mask.size() != source_image.size():
        mask = mask.scaled(
            source_image.size(),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
    mask = mask.convertToFormat(QImage.Format.Format_RGB32)
    if mask.isNull():
        raise ValueError("Не удалось преобразовать маску в оттенки серого.")

    cache_dir = DATA_DIR / "source-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = cache_dir / f"neiro-mask-{uuid4().hex}.png"
    if not mask.save(str(prepared_path), "PNG"):
        raise RuntimeError("Не удалось сохранить подготовленную маску.")
    return prepared_path, True


class ImageEngine:
    """Local SD 1.5 image engine with switchable anime checkpoints."""

    def __init__(self):
        self.model_key = "hassaku"
        self.model_path = Path()
        self.select_model(self.model_key)
        bundled_runtime = BUNDLED_RUNTIME_DIR / "stable-diffusion"
        self.runtime_dir = (
            bundled_runtime
            if bundled_runtime.exists() and any(bundled_runtime.rglob("sd-cli.exe"))
            else RUNTIME_DIR / "stable-diffusion"
        )
        bundled_controlnet = BUNDLED_MODELS_DIR / "controlnet" / CONTROLNET_MODEL_FILENAME
        self.controlnet_path = (
            bundled_controlnet if bundled_controlnet.is_file()
            else MODELS_DIR / "controlnet" / CONTROLNET_MODEL_FILENAME
        )

    @property
    def model_info(self) -> dict[str, str]:
        return IMAGE_MODEL_CATALOG[self.model_key]

    @property
    def model_name(self) -> str:
        return self.model_info["name"]

    def select_model(self, model_key: str) -> None:
        """Select a known checkpoint without loading it into RAM."""
        if model_key not in IMAGE_MODEL_CATALOG:
            raise ValueError(f"Неизвестная модель изображений: {model_key}")
        self.model_key = model_key
        filename = self.model_info["filename"]
        bundled_model = BUNDLED_MODELS_DIR / "checkpoints" / filename
        user_model = MODELS_DIR / "checkpoints" / filename
        self.model_path = bundled_model if bundled_model.is_file() else user_model

    def _find_cli(self) -> Path | None:
        if not self.runtime_dir.exists():
            return None
        found = list(self.runtime_dir.rglob("sd-cli.exe"))
        return found[0] if found else None

    def _model_is_ready(self) -> bool:
        return self.model_path.is_file()

    def download_runtime(self, progress: Progress | None = None) -> None:
        if self._find_cli():
            return
        archive = RUNTIME_DIR / "stable-diffusion-cpu.zip"
        if progress:
            progress("Скачивание CPU-движка stable-diffusion.cpp…")
        _download(SD_URL, archive, SD_SHA256, progress)
        temp = RUNTIME_DIR / "sd-extract"
        shutil.rmtree(temp, ignore_errors=True)
        _safe_extract(archive, temp)
        shutil.rmtree(self.runtime_dir, ignore_errors=True)
        temp.replace(self.runtime_dir)
        archive.unlink(missing_ok=True)
        if not self._find_cli():
            raise RuntimeError("В архиве stable-diffusion.cpp не найден sd-cli.exe")

    def download_model(self, progress: Progress | None = None) -> None:
        if self._model_is_ready():
            return
        info = self.model_info
        if progress:
            progress(f"Скачивание {info['name']} ({info['size']})…")
        _download(info["url"], self.model_path, info["sha256"], progress)
        if not self.model_path.is_file():
            raise RuntimeError(f"{info['name']} не скачалась полностью.")
        if progress:
            progress(f"{info['name']} загружена и проверена по SHA256.")

    def download_controlnet(self, progress: Progress | None = None) -> Path:
        self.controlnet_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.controlnet_path.is_file():
            require_available_memory("загрузка и подготовка управления позой", POSE_MIN_FREE_RAM_GIB)
            if progress:
                progress("Скачивание OpenPose ControlNet для изменения позы (~0,72 ГБ)…")
            _download(
                CONTROLNET_MODEL_URL,
                self.controlnet_path,
                CONTROLNET_MODEL_SHA256,
                progress,
            )
        if not self.controlnet_path.is_file():
            raise RuntimeError("Модель OpenPose ControlNet не скачалась.")
        return self.controlnet_path

    def active_model(self) -> Path:
        if not self._model_is_ready():
            raise RuntimeError(f"Сначала скачай выбранную модель {self.model_name}.")
        return self.model_path

    def prepare(self, progress: Progress | None = None) -> None:
        self.download_runtime(progress)
        self.download_model(progress)

    def generate(
        self,
        prompt: str,
        source_image: str | Path | None = None,
        mask_image: str | Path | None = None,
        pose_image: str | Path | None = None,
        strength: float = 0.45,
        steps: int = IMAGE_STEPS,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        progress: Progress | None = None,
        allow_low_steps: bool = False,
    ) -> Path:
        prompt = prompt.strip()
        negative_prompt = negative_prompt.strip()
        if not prompt:
            raise ValueError("Введите описание изображения.")
        if mask_image is not None and source_image is None:
            raise ValueError("Для маски необходимо выбрать исходное изображение.")
        if pose_image is not None and source_image is not None and mask_image is None:
            raise ValueError("Для изменения позы на исходном изображении нужна маска персонажа.")
        cli = self._find_cli()
        if cli is None:
            raise RuntimeError("Сначала скачайте CPU-движок изображений.")
        if pose_image is not None:
            require_available_memory("генерация с управлением позой", POSE_MIN_FREE_RAM_GIB)
            controlnet_path = self.download_controlnet(progress)
        else:
            controlnet_path = None
            require_available_memory("генерация изображений", IMAGE_MIN_FREE_RAM_GIB)
        model = self.active_model()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        job_id = uuid4().hex[:8]
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        if pose_image is not None and source_image is not None:
            script_source = POSE_MASKED_IMG2IMG_DGL
            script_name = "pose-masked-img2img.dgl"
        elif pose_image is not None:
            script_source = POSE_TXT2IMG_DGL
            script_name = "pose-txt2img.dgl"
        elif mask_image is not None:
            script_source = MASKED_IMG2IMG_DGL
            script_name = "masked-img2img.dgl"
        elif source_image is not None:
            script_source = IMG2IMG_DGL
            script_name = "img2img.dgl"
        else:
            script_source = TXT2IMG_DGL
            script_name = "txt2img.dgl"
        script = DATA_DIR / script_name
        script.write_text(script_source, encoding="utf-8")
        output_pattern = (GENERATED_DIR / f"neiro-{stamp}-{job_id}_%05d.png").as_posix()
        step_floor = 1 if allow_low_steps else 15
        effective_steps = max(step_floor, min(int(steps), 40))
        cfg_scale = IMAGE_CFG_SCALE

        prepared_source: Path | None = None
        cleanup_source = False
        prepared_mask: Path | None = None
        cleanup_mask = False
        try:
            args = [
                str(cli), "-M", "dgl", "--script", str(script),
                "--threads", str(IMAGE_CPU_THREADS),
                "--max-ram", "4.5" if pose_image is not None else "3.5",
                "--disable-prefetch", "--clip-skip", str(IMAGE_CLIP_SKIP),
                "--dgl-arg", f"model_path={model.as_posix()}",
                "--dgl-arg", f"output_path={output_pattern}",
                "--dgl-arg", f"prompt={prompt}",
                "--dgl-arg", f"negative_prompt={negative_prompt}",
                "--dgl-arg", f"steps={effective_steps}",
                "--dgl-arg", f"cfg_scale={cfg_scale}",
                "--dgl-arg", "method=euler_a",
                "--dgl-arg", "scheduler=discrete",
                "--dgl-arg", "rng_type=cpu",
                "--dgl-arg", f"seed={int(time.time() * 1000) % 2147483647}",
            ]
            if pose_image is not None and controlnet_path is not None:
                args.extend([
                    "--dgl-arg", f"controlnet_path={controlnet_path.as_posix()}",
                    "--dgl-arg", f"pose_image_path={Path(pose_image).resolve().as_posix()}",
                ])
            if source_image:
                prepared_source, cleanup_source = prepare_source_image(source_image)
                args.extend([
                    "--dgl-arg", f"input_image_path={prepared_source.as_posix()}",
                    "--dgl-arg", f"strength={max(0.05, min(float(strength), 1.0)):.2f}",
                ])
                if mask_image is not None:
                    prepared_mask, cleanup_mask = prepare_source_mask(mask_image, prepared_source)
                    args.extend(["--dgl-arg", f"mask_image_path={prepared_mask.as_posix()}"])
            if progress:
                task = "редактирование" if source_image else "генерация"
                scope = "область персонажа; фон за маской сохраняется" if pose_image and mask_image else (
                    "только область одежды; лицо и фон сохраняются" if mask_image else "вся картинка"
                )
                extra = " + ControlNet Q4_K (скачан отдельно)" if pose_image else ""
                progress(
                    f"{task.capitalize()} {self.model_name} на CPU: {scope}, до 512×512, {effective_steps} шагов, "
                    f"Q4_K U-Net / Q8_0 text encoder{extra}. На N150 обработка может быть медленной…"
                )
            completed = subprocess.run(
                args, cwd=DATA_DIR, text=True, capture_output=True,
                encoding="utf-8", errors="replace", timeout=3600,
                creationflags=low_priority_creation_flags(),
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "sd-cli завершился с ошибкой")[-3000:]
                raise RuntimeError(f"Генератор изображений завершился с кодом {completed.returncode}:\n{detail}")
            candidates = sorted(
                GENERATED_DIR.glob(f"neiro-{stamp}-{job_id}_*.png"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise RuntimeError("Генератор завершился, но PNG-файл не найден.")
            return candidates[0]
        finally:
            if cleanup_mask and prepared_mask is not None:
                prepared_mask.unlink(missing_ok=True)
            if cleanup_source and prepared_source is not None:
                prepared_source.unlink(missing_ok=True)
