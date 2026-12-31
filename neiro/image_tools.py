from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from uuid import uuid4
from typing import Callable

import requests
from huggingface_hub import snapshot_download
from PySide6.QtCore import QSize
from PySide6.QtGui import QImageReader

from .engines import _download, _safe_extract
from .paths import BUNDLED_MODELS_DIR, BUNDLED_RUNTIME_DIR, DATA_DIR, GENERATED_DIR, MODELS_DIR, RUNTIME_DIR
from .safety import low_priority_creation_flags, require_available_memory

Progress = Callable[[str], None]

# Small native CPU runtime: Windows x64, no CUDA toolkit.
SD_RELEASE = "master-1352-400a530"
SD_URL = (
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    f"{SD_RELEASE}/sd-master-400a530-bin-win-cpu-x64.zip"
)
SD_SHA256 = "3e33a8c40f7527dcf2a9e0942f44df200529badc1ba7e747c3bc023dcd7e4be0"

# MeinaMix V11 is an SD 1.5 anime/illustration checkpoint. The original publisher's
# model card documents OpenRAIL-M; the exact file is pinned by SHA256 below.
SD_MODEL_REPO = "Meina/MeinaMix_V11"
SD_MODEL_DOWNLOAD_REPO = "digiplay/MeinaMix_v11"
SD_MODEL_REVISION = "85dd7bf"
SD_MODEL_FILENAME = "meinamix_meinaV11.safetensors"
SD_MODEL_URL = (
    "https://huggingface.co/digiplay/MeinaMix_v11/resolve/"
    f"{SD_MODEL_REVISION}/{SD_MODEL_FILENAME}"
)
SD_MODEL_SHA256 = "54ef3e3610eee7f0f6c9f9b82eee26aa404598512d800494d1db344e3bc560b1"
SD_MODEL_DIRNAME = "meinamix-meina-v11"

# Safe low-memory profile for Intel N150-class systems.
MAX_IMAGE_SIDE = 384
IMAGE_DIMENSION_MULTIPLE = 64
IMAGE_CPU_THREADS = 2
IMAGE_MIN_FREE_RAM_GIB = 4.0
MAX_SOURCE_IMAGE_BYTES = 30 * 1024 * 1024
MAX_SOURCE_IMAGE_PIXELS = 80_000_000

TXT2IMG_DGL = r'''
var {
    model_path = "meinamix_meinaV11.safetensors"
    output_path = "output/neiro_%05d.png"
    prompt = "a beautiful anime illustration"
    negative_prompt = "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, missing fingers, malformed limbs, duplicate, text, watermark"
    seed = 42
    rng_type = "cpu"
    width = 512
    height = 512
    steps = 20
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
    model_path = "meinamix_meinaV11.safetensors"
    input_image_path = "input.png"
    output_path = "output/neiro_edit_%05d.png"
    prompt = "preserve the character identity and composition"
    negative_prompt = "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, missing fingers, malformed limbs, duplicate, text, watermark"
    seed = 42
    rng_type = "cpu"
    steps = 20
    strength = 0.65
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


class ImageEngine:
    """Local MeinaMix SD 1.5 image generation/editing on the CPU."""

    def __init__(self):
        bundled_model = BUNDLED_MODELS_DIR / "checkpoints" / SD_MODEL_FILENAME
        self.model_path = bundled_model if bundled_model.is_file() else MODELS_DIR / "checkpoints" / SD_MODEL_FILENAME
        bundled_runtime = BUNDLED_RUNTIME_DIR / "stable-diffusion"
        self.runtime_dir = (
            bundled_runtime
            if bundled_runtime.exists() and any(bundled_runtime.rglob("sd-cli.exe"))
            else RUNTIME_DIR / "stable-diffusion"
        )
        self.custom_model: Path | None = None

    def _find_cli(self) -> Path | None:
        if not self.runtime_dir.exists():
            return None
        found = list(self.runtime_dir.rglob("sd-cli.exe"))
        return found[0] if found else None

    def _model_is_ready(self) -> bool:
        if self.custom_model is not None:
            return self.custom_model.is_file()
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
        if progress:
            progress("Скачивание MeinaMix V11 для аниме и рисованных персонажей (~2,13 ГБ)…")
        _download(SD_MODEL_URL, self.model_path, SD_MODEL_SHA256, progress)
        if not self.model_path.is_file():
            raise RuntimeError("MeinaMix V11 не скачалась полностью.")
        if progress:
            progress("MeinaMix V11 загружена и проверена по SHA256.")

    def set_custom_model(self, path: str | Path | None) -> None:
        if path is None:
            self.custom_model = None
            return
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        if candidate.suffix.lower() not in {".safetensors", ".ckpt"}:
            raise ValueError("Для пользовательской модели SD 1.5 выбери .safetensors или .ckpt")
        self.custom_model = candidate

    def active_model(self) -> Path:
        candidate = self.custom_model or self.model_path
        if not candidate.is_file():
            raise RuntimeError("Сначала скачай MeinaMix V11.")
        return candidate

    def prepare(self, progress: Progress | None = None) -> None:
        self.download_runtime(progress)
        self.download_model(progress)

    def generate(
        self,
        prompt: str,
        source_image: str | Path | None = None,
        strength: float = 0.65,
        steps: int = 20,
        negative_prompt: str = (
            "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, "
            "missing fingers, malformed limbs, duplicate, text, watermark"
        ),
        progress: Progress | None = None,
    ) -> Path:
        prompt = prompt.strip()
        negative_prompt = negative_prompt.strip()
        if not prompt:
            raise ValueError("Введите описание изображения.")
        cli = self._find_cli()
        if cli is None:
            raise RuntimeError("Сначала скачайте CPU-движок изображений.")
        require_available_memory("генерация изображений", IMAGE_MIN_FREE_RAM_GIB)
        model = self.active_model()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        script = DATA_DIR / ("img2img.dgl" if source_image else "txt2img.dgl")
        script.write_text(IMG2IMG_DGL if source_image else TXT2IMG_DGL, encoding="utf-8")
        output_pattern = (GENERATED_DIR / f"neiro-{stamp}_%05d.png").as_posix()
        effective_steps = max(15, min(int(steps), 30))
        cfg_scale = 7.0

        prepared_source: Path | None = None
        cleanup_source = False
        try:
            args = [
                str(cli), "-M", "dgl", "--script", str(script),
                "--threads", str(IMAGE_CPU_THREADS), "--max-ram", "3.5", "--disable-prefetch",
                "--dgl-arg", f"model_path={model.as_posix()}",
                "--dgl-arg", f"output_path={output_pattern}",
                "--dgl-arg", f"prompt={prompt}",
                "--dgl-arg", f"negative_prompt={negative_prompt}",
                "--dgl-arg", f"steps={effective_steps}",
                "--dgl-arg", f"cfg_scale={cfg_scale}",
                "--dgl-arg", "method=euler_a",
                "--dgl-arg", "scheduler=discrete",
                "--dgl-arg", "rng_type=cpu",
                "--dgl-arg", f"seed={int(time.time()) % 2147483647}",
            ]
            if source_image:
                prepared_source, cleanup_source = prepare_source_image(source_image)
                args.extend([
                    "--dgl-arg", f"input_image_path={prepared_source.as_posix()}",
                    "--dgl-arg", f"strength={max(0.05, min(float(strength), 1.0)):.2f}",
                ])
            if progress:
                task = "редактирование" if source_image else "генерация"
                progress(
                    f"{task.capitalize()} MeinaMix V11 на CPU: 512px, {effective_steps} шагов, "
                    "Q4_K U-Net / Q8_0 текстовый энкодер. На N150 это может занять время…"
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
                GENERATED_DIR.glob(f"neiro-{stamp}_*.png"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise RuntimeError("Генератор завершился, но PNG-файл не найден.")
            return candidates[0]
        finally:
            if cleanup_source and prepared_source is not None:
                prepared_source.unlink(missing_ok=True)
class ImageEngine:
    """Optional CPU image generation/editing through stable-diffusion.cpp."""

    def __init__(self):
        bundled_runtime = BUNDLED_RUNTIME_DIR / "stable-diffusion"
        self.runtime_dir = (
            bundled_runtime
            if bundled_runtime.exists() and any(bundled_runtime.rglob("sd-cli.exe"))
            else RUNTIME_DIR / "stable-diffusion"
        )
        bundled_model = BUNDLED_MODELS_DIR / SD_MODEL_DIRNAME
        bundled_ready = all((bundled_model / rel).is_file() for rel in SD_REQUIRED_FILES)
        self.model_path = bundled_model if bundled_ready else MODELS_DIR / SD_MODEL_DIRNAME
        bundled_lora = BUNDLED_MODELS_DIR / "loras" / LCM_LORA_FILENAME
        self.lcm_lora_path = bundled_lora if bundled_lora.is_file() else LCM_LORA_PATH
        self.custom_model: Path | None = None

    def _find_cli(self) -> Path | None:
        if not self.runtime_dir.exists():
            return None
        found = list(self.runtime_dir.rglob("sd-cli.exe"))
        return found[0] if found else None

    def _model_is_ready(self) -> bool:
        if self.custom_model is not None:
            return self.custom_model.is_file()
        return all((self.model_path / rel).is_file() for rel in SD_REQUIRED_FILES)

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
        if progress:
            progress("Скачивание SD1.5 Uncensored Photoreal (~2,14 ГБ) из Hugging Face…")
        self.model_path.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=SD_MODEL_REPO,
                revision=SD_MODEL_REVISION,
                local_dir=str(self.model_path),
                allow_patterns=[
                    "model_index.json",
                    "README.md",
                    "scheduler/*",
                    "text_encoder/*",
                    "tokenizer/*",
                    "unet/*",
                    "vae/*",
                ],
            )
        except Exception as exc:
            raise RuntimeError(f"Не удалось скачать модель изображений: {exc}") from exc
        missing = [name for name in SD_REQUIRED_FILES if not (self.model_path / name).is_file()]
        if missing:
            raise RuntimeError("Модель скачана не полностью; отсутствуют: " + ", ".join(missing))
        if progress:
            progress("Uncensored SD1.5 загружена и проверена")

    def download_lcm_lora(self, progress: Progress | None = None) -> None:
        if self.lcm_lora_path.is_file():
            return
        if progress:
            progress("Скачивание LCM-LoRA для ускорения генерации (~135 МБ)…")
        _download(LCM_LORA_URL, self.lcm_lora_path, LCM_LORA_SHA256, progress)

    def set_custom_model(self, path: str | Path | None) -> None:
        if path is None:
            self.custom_model = None
            return
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        if candidate.suffix.lower() not in {".safetensors", ".ckpt"}:
            raise ValueError("Для пользовательского SD 1.5 checkpoint выбери .safetensors или .ckpt")
        self.custom_model = candidate

    def active_model(self) -> Path:
        candidate = self.custom_model or self.model_path
        if self.custom_model is not None:
            if not candidate.is_file():
                raise RuntimeError("Выбранный checkpoint не найден.")
        elif not self._model_is_ready():
            raise RuntimeError("Сначала скачай модель SD1.5 Uncensored.")
        return candidate

    def prepare(self, progress: Progress | None = None) -> None:
        self.download_runtime(progress)
        if self.custom_model is None:
            self.download_model(progress)
        if self.custom_model is None:
            self.download_lcm_lora(progress)
        elif progress:
            progress("Выбран пользовательский checkpoint. LCM-LoRA не применяется автоматически.")

    def generate(
        self,
        prompt: str,
        source_image: str | Path | None = None,
        strength: float = 0.45,
        steps: int = 4,
        progress: Progress | None = None,
    ) -> Path:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Введите описание изображения.")
        cli = self._find_cli()
        if cli is None:
            raise RuntimeError("Сначала скачайте CPU-движок изображений.")
        require_available_memory("генерация изображений", IMAGE_MIN_FREE_RAM_GIB)
        model = self.active_model()
        use_lcm = self.custom_model is None and self.lcm_lora_path.is_file()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        script = DATA_DIR / ("img2img.dgl" if source_image else "txt2img.dgl")
        script.write_text(IMG2IMG_DGL if source_image else TXT2IMG_DGL, encoding="utf-8")
        output_pattern = (GENERATED_DIR / f"neiro-{stamp}_%05d.png").as_posix()
        effective_steps = max(2, min(int(steps), 4)) if use_lcm else max(8, min(int(steps), 12))
        cfg_scale = 1.0 if use_lcm else 7.0
        method = "lcm" if use_lcm else "euler_a"
        scheduler = "lcm" if use_lcm else "discrete"

        prepared_source: Path | None = None
        cleanup_source = False
        try:
            args = [
                str(cli), "-M", "dgl", "--script", str(script),
                "--threads", str(IMAGE_CPU_THREADS), "--max-ram", "3.5", "--disable-prefetch",
                "--dgl-arg", f"model_path={model.as_posix()}",
                "--dgl-arg", f"output_path={output_pattern}",
                "--dgl-arg", f"prompt={prompt}",
                "--dgl-arg", f"steps={effective_steps}",
                "--dgl-arg", f"cfg_scale={cfg_scale}",
                "--dgl-arg", f"method={method}",
                "--dgl-arg", f"scheduler={scheduler}",
                "--dgl-arg", f"use_lcm={'true' if use_lcm else 'false'}",
                "--dgl-arg", "rng_type=cpu",
                "--dgl-arg", f"seed={int(time.time()) % 2147483647}",
            ]
            if use_lcm:
                args.extend(["--dgl-arg", f"lora_path={self.lcm_lora_path.as_posix()}"])
            if source_image:
                prepared_source, cleanup_source = prepare_source_image(source_image)
                args.extend([
                    "--dgl-arg", f"input_image_path={prepared_source.as_posix()}",
                    "--dgl-arg", f"strength={max(0.05, min(float(strength), 1.0)):.2f}",
                ])
            if progress:
                profile = "LCM-LoRA, 4-bit U-Net / 8-bit text encoder" if use_lcm else "обычный SD1.5 sampler"
                progress(f"Генерация на CPU ({profile}). На N150 это может занять много времени…")
            creation_flags = low_priority_creation_flags()
            completed = subprocess.run(
                args, cwd=DATA_DIR, text=True, capture_output=True,
                encoding="utf-8", errors="replace", timeout=1800,
                creationflags=creation_flags,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "sd-cli завершился с ошибкой")[-3000:]
                raise RuntimeError(f"Генератор изображений завершился с кодом {completed.returncode}:\n{detail}")
            candidates = sorted(
                GENERATED_DIR.glob(f"neiro-{stamp}_*.png"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise RuntimeError("Генератор завершился, но PNG-файл не найден.")
            return candidates[0]
        finally:
            if cleanup_source and prepared_source is not None:
                prepared_source.unlink(missing_ok=True)
