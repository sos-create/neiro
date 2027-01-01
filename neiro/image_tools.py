from __future__ import annotations

import errno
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
from .paths import (
    BUNDLED_MODELS_DIR, BUNDLED_RUNTIME_DIR, DATA_DIR, GENERATED_DIR, RUNTIME_DIR,
    ensure_data_dirs,
)
from .safety import (
    DiskSpaceError,
    low_priority_creation_flags,
    require_available_memory,
    require_free_disk,
    run_in_memory_limited_job,
)

Progress = Callable[[str], None]

# Stable-diffusion.cpp release containing the Anima DGL backend.
SD_RELEASE = "master-1352-400a530"
SD_URL = (
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    f"{SD_RELEASE}/sd-master-400a530-bin-win-cpu-x64.zip"
)
SD_SHA256 = "3e33a8c40f7527dcf2a9e0942f44df200529badc1ba7e747c3bc023dcd7e4be0"

# One integrated anime generator: Anima Aesthetic 1.1 Q4_K with its native
# Qwen3-0.6B text encoder and Qwen Image VAE. No separate translator or chat model.
# This non-Turbo checkpoint uses CFG guidance and understands Anima's nsfw/explicit tags.
ANIMA_MODEL_NAME = "Anima Aesthetic 1.1 Q4_K"
ANIMA_MODEL_FILENAME = "Anima-Aesthetic-1.1-Q4_K.gguf"
ANIMA_MODEL_URL = (
    "https://huggingface.co/ifsin/Anima-Aesthetic/resolve/main/"
    + ANIMA_MODEL_FILENAME
)
ANIMA_MODEL_SHA256 = "2ae5f00754fc4d0168b615561e21e46eb804d8399b04ee70c2f8a82e9e554457"
ANIMA_MODEL_BYTES = 1_200_000_000

ANIMA_TEXT_FILENAME = "Qwen3-0.6B-Base-Q8_0.gguf"
ANIMA_TEXT_URL = (
    "https://huggingface.co/ifsin/Anima-Aesthetic/resolve/main/"
    + ANIMA_TEXT_FILENAME
)
ANIMA_TEXT_SHA256 = "b58224dbe347c76ce96b84f38b07f8cc874d35e7c8141d89b5a6d2d3279446bc"
ANIMA_TEXT_BYTES = 600_000_000

ANIMA_VAE_FILENAME = "Qwen-Image-VAE-F16-Image.safetensors"
ANIMA_VAE_URL = (
    "https://huggingface.co/ifsin/Anima-Aesthetic/resolve/main/"
    + ANIMA_VAE_FILENAME
)
ANIMA_VAE_SHA256 = "1f141814a748430903162274b7436f1d12ad0c907b2f6984a1d4aef57f03ed79"
ANIMA_VAE_BYTES = 90_000_000

ANIMA_MODEL_DIR = BUNDLED_MODELS_DIR / "anima"
ANIMA_MODEL_PATH = ANIMA_MODEL_DIR / ANIMA_MODEL_FILENAME
ANIMA_TEXT_PATH = ANIMA_MODEL_DIR / ANIMA_TEXT_FILENAME
ANIMA_VAE_PATH = ANIMA_MODEL_DIR / ANIMA_VAE_FILENAME

# Hard limit is applied with a Windows Job Object to the sd-cli process.
# --max-ram limits managed model weight buffers; the Job Object additionally
# caps the process commit size, including temporary compute allocations.
IMAGE_PROCESS_RAM_LIMIT_GIB = 6.0
IMAGE_MANAGED_WEIGHT_RAM_GIB = 4.6
IMAGE_MIN_FREE_RAM_GIB = 2.0
IMAGE_MIN_FREE_DISK_GIB = 2.0
IMAGE_CPU_THREADS = min(max(2, __import__("os").cpu_count() or 2), 4)

MAX_IMAGE_SIDE = 512
IMAGE_DIMENSION_MULTIPLE = 64
IMAGE_STEPS = 20
IMAGE_CFG_SCALE = 4.0
ANIMA_NEGATIVE_PROMPT = (
    "worst quality, low quality, score_1, score_2, score_3, artist name, "
    "blurry, jpeg artifacts, chromatic aberration"
)
MAX_SOURCE_IMAGE_BYTES = 30 * 1024 * 1024
MAX_SOURCE_IMAGE_PIXELS = 80_000_000
MAX_PROMPT_CHARS = 6000

ANIMA_TXT2IMG_DGL = r"""
var {
    model_path = "Anima-Aesthetic-1.1-Q4_K.gguf"
    text_path = "Qwen3-0.6B-Base-Q8_0.gguf"
    vae_path = "Qwen-Image-VAE-F16-Image.safetensors"
    output_path = "generated/neiro_%05d.png"
    prompt = "anime illustration, masterpiece"
    seed = 42
    rng_type = "cpu"
    width = 512
    height = 512
    steps = 20
    method = "euler"
    scheduler = "discrete"
    cfg_scale = 4.0
    negative_prompt = "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration"
}
fn main() {
    model = load_dit(model_path, family = "anima", params_backend = "cpu")
    text = load_text_encoder(text_path, family = "anima", params_backend = "cpu")
    vae = load_vae(vae_path, family = "anima", params_backend = "cpu")
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    positive = encode_prompt(text, prompt, width = width, height = height)
    pos = predictor(model, positive)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    neg = predictor(model, negative)
    guided = cfg(pos, neg, scale = cfg_scale)
    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    image = vae_decode(vae, dit_to_vae_latents(vae, latent))
    saved_path = image::save(output_path, image)
    return {output_path = saved_path}
}
"""

ANIMA_IMG2IMG_DGL = r"""
var {
    model_path = "Anima-Aesthetic-1.1-Q4_K.gguf"
    text_path = "Qwen3-0.6B-Base-Q8_0.gguf"
    vae_path = "Qwen-Image-VAE-F16-Image.safetensors"
    input_image_path = "input.png"
    output_path = "generated/neiro_edit_%05d.png"
    prompt = "anime illustration, preserve the character identity and composition"
    seed = 42
    rng_type = "cpu"
    steps = 20
    strength = 0.55
    width = 512
    height = 512
    method = "euler"
    scheduler = "discrete"
    cfg_scale = 4.0
    negative_prompt = "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration"
}
fn slice_sigmas_by_strength(sigmas, strength) {
    total_steps = tensor::numel(sigmas) - 1
    retained = math::min(math::floor(total_steps * strength) + 1, total_steps)
    return sigmas[total_steps - retained:]
}
fn main() {
    input_image = image::load(input_image_path)
    shape = tensor::shape(input_image)
    pixels = image::to_f32(input_image, channels = 3)
    model = load_dit(model_path, family = "anima", params_backend = "cpu")
    text = load_text_encoder(text_path, family = "anima", params_backend = "cpu")
    vae = load_vae(vae_path, family = "anima", params_backend = "cpu")
    encode_rng = make_rng(rng_type, seed = seed)
    base = vae_to_dit_latents(vae, vae_encode(vae, pixels, rng = encode_rng))
    positive = encode_prompt(text, prompt, width = width, height = height)
    pos = predictor(model, positive)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    neg = predictor(model, negative)
    guided = cfg(pos, neg, scale = cfg_scale)
    full_sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    image = vae_decode(vae, dit_to_vae_latents(vae, latent))
    saved_path = image::save(output_path, image)
    return {output_path = saved_path}
}
"""

ANIMA_MASKED_IMG2IMG_DGL = r"""
var {
    model_path = "Anima-Aesthetic-1.1-Q4_K.gguf"
    text_path = "Qwen3-0.6B-Base-Q8_0.gguf"
    vae_path = "Qwen-Image-VAE-F16-Image.safetensors"
    input_image_path = "input.png"
    mask_image_path = "mask.png"
    output_path = "generated/neiro_masked_edit_%05d.png"
    prompt = "anime illustration, preserve the character identity, face and unmasked details"
    seed = 42
    rng_type = "cpu"
    steps = 20
    strength = 0.72
    width = 512
    height = 512
    method = "euler"
    scheduler = "discrete"
    cfg_scale = 4.0
    negative_prompt = "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration"
}
fn slice_sigmas_by_strength(sigmas, strength) {
    total_steps = tensor::numel(sigmas) - 1
    retained = math::min(math::floor(total_steps * strength) + 1, total_steps)
    return sigmas[total_steps - retained:]
}
fn main() {
    input_image = image::load(input_image_path)
    mask_image = image::load(mask_image_path, channels = 3)
    shape = tensor::shape(input_image)
    pixels = image::to_f32(input_image, channels = 3)
    gray = tensor::grayscale(mask_image, axis = 0)
    binary = tensor::threshold(gray, threshold = 128, low = 0, high = 255)
    region = tensor::interpolate(binary, size = [width, height], axes = [1, 2], mode = "nearest_exact")
    blend_mask = tensor::gaussian_blur(image::to_f32(region), radius = 5, sigma = 2.5)
    model = load_dit(model_path, family = "anima", params_backend = "cpu")
    text = load_text_encoder(text_path, family = "anima", params_backend = "cpu")
    vae = load_vae(vae_path, family = "anima", params_backend = "cpu")
    encode_rng = make_rng(rng_type, seed = seed)
    base = vae_to_dit_latents(vae, vae_encode(vae, pixels, rng = encode_rng))
    positive = encode_prompt(text, prompt, width = width, height = height)
    pos = predictor(model, positive)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    neg = predictor(model, negative)
    guided = cfg(pos, neg, scale = cfg_scale)
    full_sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    generated = vae_decode(vae, dit_to_vae_latents(vae, latent))
    result = tensor::lerp(pixels, image::to_f32(generated, channels = 3), blend_mask)
    saved_path = image::save(output_path, image::to_u8(result))
    return {output_path = saved_path}
}
"""


_NSFW_TERMS = re.compile(
    r"(?:\bhentai\b|\bnsfw\b|\bexplicit\b|\bnude\b|\bnudity\b|"
    r"\bnaked\b|\btopless\b|\bsex(?:ual)?\b|хентай|ню\b|"
    r"эрот\w*|порн\w*|обнаж\w*|гол(?:ая|ый|ое|ые|ым|ую|ой)|"
    r"раздеть|раздет\w*|разден\w*|раздева\w*|"
    r"(?:сним\w*|снят\w*|убер\w*|убр\w*|удал\w*)\s+(?:всю\s+)?одежд\w*|"
    r"remove\s+(?:all\s+)?(?:clothes|clothing)|undress\w*|strip\s+(?:off\s+)?clothes|"
    r"без\s+одежды|секс\w*)",
    re.IGNORECASE,
)
_HENTAI_TERMS = re.compile(r"(?:\bhentai\b|хентай)", re.IGNORECASE)
_MINOR_TERMS = re.compile(
    r"(?:\bunderage\b|\bminor\b|\bchild(?:ren)?\b|\bkid\b|\bboys?\b|"
    r"\bloli\b|\bshota\b|\bteen\w*|\bpreteen\w*|\bschoolgirl\b|"
    r"\bschoolboy\b|\byoung\s+(?:girl|boy|child)\b|\blittle\s+(?:girl|boy|child)\b|несовершеннолетн\w*|малолетн\w*|детск\w*|"
    r"реб[её]нок|девочк\w*|мальчик\w*|школьниц\w*|школьник\w*|подрост\w*|"
    r"\b(?:[1-9]|1[0-7])(?:[- ]?(?:years?[- ]?old|yo|y/o))\b|"
    r"\b(?:[1-9]|1[0-7])(?:[- ]?летн\w*|[- ]+лет)\b|"
    r"\baged\s*(?:[1-9]|1[0-7])\b)",
    re.IGNORECASE,
)


def _validate_prompt(prompt: str) -> str:
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Введите описание изображения.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Запрос слишком длинный: максимум {MAX_PROMPT_CHARS} символов.")

    # Anima's published tag vocabulary distinguishes safe/sensitive/nsfw/explicit.
    # Preserve the user's Russian sentence; Qwen3 reads it natively, with no translator.
    lowered = prompt.casefold()
    is_nsfw = bool(_NSFW_TERMS.search(prompt))
    if is_nsfw and _MINOR_TERMS.search(prompt):
        raise ValueError(
            "Для сексуальных изображений разрешены только совершеннолетние "
            "вымышленные персонажи. Убери упоминания несовершеннолетия."
        )

    prefix = ["masterpiece", "best quality"]
    if is_nsfw:
        prefix.extend(["nsfw", "explicit"])
        if _HENTAI_TERMS.search(prompt):
            prefix.append("hentai")
    else:
        # The model card recommends the safe tag for ordinary non-NSFW prompts.
        prefix.append("safe")
    missing_tags = [tag for tag in prefix if tag.casefold() not in lowered]
    if missing_tags:
        prompt = ", ".join(missing_tags) + ", " + prompt
    return prompt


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
    width_ok = original_size.width() % IMAGE_DIMENSION_MULTIPLE == 0
    height_ok = original_size.height() % IMAGE_DIMENSION_MULTIPLE == 0
    if longest_side <= MAX_IMAGE_SIDE and width_ok and height_ok:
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
        raise ValueError("Не удалось преобразовать маску.")
    cache_dir = DATA_DIR / "source-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = cache_dir / f"neiro-mask-{uuid4().hex}.png"
    if not mask.save(str(prepared_path), "PNG"):
        raise RuntimeError("Не удалось сохранить подготовленную маску.")
    return prepared_path, True


class ImageEngine:
    """Anima Aesthetic anime generator with native Russian prompts and NSFW tags."""

    def __init__(self):
        self.model_path = ANIMA_MODEL_PATH
        self.text_path = ANIMA_TEXT_PATH
        self.vae_path = ANIMA_VAE_PATH
        bundled_runtime = BUNDLED_RUNTIME_DIR / "stable-diffusion"
        self.runtime_dir = (
            bundled_runtime
            if bundled_runtime.exists() and any(bundled_runtime.rglob("sd-cli.exe"))
            else DATA_DIR / "runtime" / "stable-diffusion"
        )

    @property
    def model_name(self) -> str:
        return ANIMA_MODEL_NAME

    def _find_cli(self) -> Path | None:
        if not self.runtime_dir.exists():
            return None
        found = list(self.runtime_dir.rglob("sd-cli.exe"))
        return found[0] if found else None

    def _model_is_ready(self) -> bool:
        return (
            self.model_path.is_file()
            and self.text_path.is_file()
            and self.vae_path.is_file()
        )

    def download_runtime(self, progress: Progress | None = None) -> None:
        if self._find_cli():
            return
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        archive = RUNTIME_DIR / "stable-diffusion-cpu.zip"
        if progress:
            progress("Подготавливаю CPU-движок Anima…")
        _download(SD_URL, archive, SD_SHA256, progress)
        temp = RUNTIME_DIR / "sd-extract"
        shutil.rmtree(temp, ignore_errors=True)
        _safe_extract(archive, temp)
        shutil.rmtree(self.runtime_dir, ignore_errors=True)
        temp.replace(self.runtime_dir)
        archive.unlink(missing_ok=True)
        if not self._find_cli():
            raise RuntimeError("В архиве stable-diffusion.cpp не найден sd-cli.exe")

    def prepare(self, progress: Progress | None = None) -> None:
        missing = [p for p in (self.model_path, self.text_path, self.vae_path) if not p.is_file()]
        if missing:
            raise RuntimeError(
                "В установке отсутствуют компоненты Anima: "
                + ", ".join(p.name for p in missing)
                + ". Переустанови комплект Neiro целиком."
            )
        if self._find_cli() is None:
            self.download_runtime(progress)

    def generate(
        self,
        prompt: str,
        source_image: str | Path | None = None,
        mask_image: str | Path | None = None,
        strength: float = 0.55,
        steps: int = IMAGE_STEPS,
        progress: Progress | None = None,
        width: int = 512,
        height: int = 512,
    ) -> Path:
        prompt = _validate_prompt(prompt)
        if mask_image is not None and source_image is None:
            raise ValueError("Для кистевой маски сначала выбери исходное изображение.")
        if not 0.05 <= float(strength) <= 1.0:
            raise ValueError("Сила изменения должна быть от 0.05 до 1.00.")
        if width not in (512,) or height not in (512,):
            raise ValueError("Для стабильного режима с лимитом 6 ГБ пока доступно 512×512.")

        ensure_data_dirs()
        require_available_memory(
            "генерация Anima",
            IMAGE_MIN_FREE_RAM_GIB,
        )
        require_free_disk(
            "генерация изображения",
            DATA_DIR,
            IMAGE_MIN_FREE_DISK_GIB,
        )
        cli = self._find_cli()
        if cli is None:
            raise RuntimeError("CPU-движок sd-cli.exe не найден. Переустанови Neiro.")

        missing = [p.name for p in (self.model_path, self.text_path, self.vae_path) if not p.is_file()]
        if missing:
            raise RuntimeError("Нет компонентов Anima: " + ", ".join(missing))

        stamp = time.strftime("%Y%m%d-%H%M%S")
        job_id = uuid4().hex[:8]
        output_dir = GENERATED_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        require_free_disk("сохранение результата", output_dir, IMAGE_MIN_FREE_DISK_GIB)
        script_source = ANIMA_MASKED_IMG2IMG_DGL if mask_image else (
            ANIMA_IMG2IMG_DGL if source_image else ANIMA_TXT2IMG_DGL
        )
        script = DATA_DIR / f"anima-{job_id}.dgl"
        output_pattern = (output_dir / f"neiro-{stamp}-{job_id}_%05d.png").as_posix()
        effective_steps = max(8, min(int(steps), 30))
        prepared_source: Path | None = None
        cleanup_source = False
        prepared_mask: Path | None = None
        cleanup_mask = False

        try:
            if source_image is not None:
                prepared_source, cleanup_source = prepare_source_image(source_image)
                source = QImage(str(prepared_source))
                if source.isNull():
                    raise ValueError("Не удалось открыть подготовленное исходное изображение.")
                width, height = source.width(), source.height()
            script.write_text(script_source, encoding="utf-8")
            args = [
                str(cli), "-M", "dgl", "--script", str(script),
                "--threads", str(IMAGE_CPU_THREADS),
                "--max-ram", f"{IMAGE_MANAGED_WEIGHT_RAM_GIB:.1f}",
                "--disable-prefetch", "--mmap",
                "--dgl-arg", f"model_path={self.model_path.as_posix()}",
                "--dgl-arg", f"text_path={self.text_path.as_posix()}",
                "--dgl-arg", f"vae_path={self.vae_path.as_posix()}",
                "--dgl-arg", f"output_path={output_pattern}",
                "--dgl-arg", f"prompt={prompt}",
                "--dgl-arg", f"negative_prompt={ANIMA_NEGATIVE_PROMPT}",
                "--dgl-arg", f"cfg_scale={IMAGE_CFG_SCALE:.1f}",
                "--dgl-arg", f"steps={effective_steps}",
                "--dgl-arg", f"seed={int(time.time_ns() % 2147483647)}",
                "--dgl-arg", "method=euler",
                "--dgl-arg", "scheduler=discrete",
                "--dgl-arg", f"width={width}",
                "--dgl-arg", f"height={height}",
            ]
            if prepared_source is not None:
                args.extend([
                    "--dgl-arg", f"input_image_path={prepared_source.as_posix()}",
                    "--dgl-arg", f"strength={float(strength):.3f}",
                ])
                if mask_image is not None:
                    prepared_mask, cleanup_mask = prepare_source_mask(mask_image, prepared_source)
                    args.extend(["--dgl-arg", f"mask_image_path={prepared_mask.as_posix()}"])

            if progress:
                mode = "редактирую выделенную область" if mask_image else (
                    "редактирую исходник" if source_image else "создаю изображение"
                )
                progress(
                    f"Anima Aesthetic 1.1: {mode}; русский запрос напрямую, NSFW-теги по запросу, "
                    f"512×512, {effective_steps} шагов, CFG {IMAGE_CFG_SCALE:.1f}, CPU {IMAGE_CPU_THREADS} потока, "
                    f"ограничение процесса {IMAGE_PROCESS_RAM_LIMIT_GIB:.0f} ГБ RAM…"
                )

            try:
                completed = run_in_memory_limited_job(
                    args,
                    cwd=DATA_DIR,
                    timeout=3600,
                    memory_limit_gib=IMAGE_PROCESS_RAM_LIMIT_GIB,
                    creationflags=low_priority_creation_flags(),
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Генерация превысила лимит 60 минут и была остановлена.") from exc
            except OSError as exc:
                if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112:
                    usage = shutil.disk_usage(DATA_DIR)
                    raise DiskSpaceError(
                        f"На диске закончилось место во время генерации. "
                        f"Осталось {usage.free / (1024 ** 3):.1f} ГБ. "
                        "Смени папку хранения на другой диск и повтори."
                    ) from exc
                raise

            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "sd-cli завершился с ошибкой")[-3500:]
                if completed.returncode in (1455, -1073741801):
                    raise RuntimeError(
                        "Генератор достиг предела памяти 6 ГБ и был остановлен. "
                        "Закрой браузер и другие тяжёлые программы; попробуй снова."
                    )
                raise RuntimeError(
                    f"Anima Aesthetic завершилась с кодом {completed.returncode}:\n{detail}"
                )

            candidates = sorted(
                output_dir.glob(f"neiro-{stamp}-{job_id}_*.png"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise RuntimeError("Anima закончила работу, но итоговый PNG не найден.")
            return candidates[0]
        finally:
            if cleanup_mask and prepared_mask is not None:
                prepared_mask.unlink(missing_ok=True)
            if cleanup_source and prepared_source is not None:
                prepared_source.unlink(missing_ok=True)
            script.unlink(missing_ok=True)
