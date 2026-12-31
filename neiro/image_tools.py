from __future__ import annotations

import hashlib
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Callable

from .engines import _download, _safe_extract
from .paths import DATA_DIR, GENERATED_DIR, MODELS_DIR, RUNTIME_DIR

Progress = Callable[[str], None]

SD_RELEASE = "master-1352-400a530"
SD_URL = (
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    f"{SD_RELEASE}/sd-master-400a530-bin-win-cpu-x64.zip"
)
SD_SHA256 = "3e33a8c40f7527dcf2a9e0942f44df200529badc1ba7e747c3bc023dcd7e4be0"

SD_MODEL_URL = (
    "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/"
    "resolve/f03de327dd89b501a01da37fc5240cf4fdba85a1/v1-5-pruned-emaonly.safetensors"
)
SD_MODEL_SHA256 = "6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa"
SD_MODEL_NAME = "v1-5-pruned-emaonly.safetensors"

TXT2IMG_DGL = r'''
var {
    model_path = "model.safetensors"
    lora_paths = []
    lora_strengths = []
    output_path = "output/neiro_%05d.png"
    prompt = "a beautiful landscape"
    negative_prompt = ""
    seed = 42
    rng_type = "cpu"
    width = 512
    height = 512
    steps = 16
    cfg_scale = 7.0
    method = "euler_a"
    scheduler = "discrete"
}
fn main() {
    loras = load_loras(lora_paths)
    base_model = load_unet(model_path, family = "sd1")
    model = apply_loras(base_model, loras, weights = lora_strengths)
    base_text = load_text_encoder(model_path, family = "sd1")
    text = apply_loras(base_text, loras, weights = lora_strengths, require_match = false)
    vae = load_vae(model_path, family = "sd1")
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    positive = encode_prompt(text, prompt, width = width, height = height)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    pos = predictor(model, positive)
    neg = predictor(model, negative)
    guided = cfg(pos, neg, scale = cfg_scale)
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
    model_path = "model.safetensors"
    lora_paths = []
    lora_strengths = []
    input_image_path = "input.png"
    output_path = "output/neiro_edit_%05d.png"
    prompt = "make the image cinematic"
    negative_prompt = ""
    seed = 42
    rng_type = "cpu"
    steps = 16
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
    width = tensor::shape(input_image)[1]
    height = tensor::shape(input_image)[2]
    loras = load_loras(lora_paths)
    base_model = load_unet(model_path, family = "sd1")
    model = apply_loras(base_model, loras, weights = lora_strengths)
    base_text = load_text_encoder(model_path, family = "sd1")
    text = apply_loras(base_text, loras, weights = lora_strengths, require_match = false)
    vae = load_vae(model_path, family = "sd1")
    encode_rng = make_rng(rng_type, seed = seed)
    source = fit_canvas(input_image, width, height, mode = "nearest")
    base = vae_to_unet_latents(vae, vae_encode(vae, image::to_f32(source, channels = 3), rng = encode_rng))
    positive = encode_prompt(text, prompt, width = width, height = height)
    negative = encode_prompt(text, negative_prompt, width = width, height = height)
    pos = predictor(model, positive)
    neg = predictor(model, negative)
    guided = cfg(pos, neg, scale = cfg_scale)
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


class ImageEngine:
    """Optional CPU image generation/editing through stable-diffusion.cpp."""

    def __init__(self):
        self.runtime_dir = RUNTIME_DIR / "stable-diffusion"
        self.model_path = MODELS_DIR / "sd15" / SD_MODEL_NAME
        self.custom_model: Path | None = None

    def _find_cli(self) -> Path | None:
        if not self.runtime_dir.exists():
            return None
        found = list(self.runtime_dir.rglob("sd-cli.exe"))
        return found[0] if found else None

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
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.model_path.exists():
            if progress:
                progress("Скачивание SD 1.5 checkpoint (несколько ГБ)…")
            _download(SD_MODEL_URL, self.model_path, SD_MODEL_SHA256, progress)

    def set_custom_model(self, path: str | Path | None) -> None:
        if path is None:
            self.custom_model = None
            return
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        if candidate.suffix.lower() not in {".safetensors", ".ckpt", ".gguf"}:
            raise ValueError("Поддерживаются checkpoint .safetensors, .ckpt и .gguf")
        self.custom_model = candidate

    def active_model(self) -> Path:
        candidate = self.custom_model or self.model_path
        if not candidate.is_file():
            raise RuntimeError("Сначала подготовьте генератор или выберите свой checkpoint.")
        return candidate

    def prepare(self, progress: Progress | None = None) -> None:
        self.download_runtime(progress)
        if self.custom_model is None:
            self.download_model(progress)
        elif progress:
            progress("Используется выбранный checkpoint; скачивание стандартной SD 1.5 пропущено.")

    def generate(
        self,
        prompt: str,
        source_image: str | Path | None = None,
        strength: float = 0.45,
        steps: int = 16,
        progress: Progress | None = None,
    ) -> Path:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Введите описание изображения.")
        cli = self._find_cli()
        if cli is None:
            raise RuntimeError("Сначала скачайте CPU-движок изображений.")
        model = self.active_model()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        script = DATA_DIR / ("img2img.dgl" if source_image else "txt2img.dgl")
        script.write_text(IMG2IMG_DGL if source_image else TXT2IMG_DGL, encoding="utf-8")
        output_pattern = (GENERATED_DIR / f"neiro-{stamp}_%05d.png").as_posix()
        args = [
            str(cli), "-M", "dgl", "--script", str(script),
            "--dgl-arg", f"model_path={model.as_posix()}",
            "--dgl-arg", f"output_path={output_pattern}",
            "--dgl-arg", f"prompt={prompt}",
            "--dgl-arg", f"steps={max(4, min(int(steps), 30))}",
            "--dgl-arg", "rng_type=cpu",
            "--dgl-arg", f"seed={int(time.time()) % 2147483647}",
        ]
        if source_image:
            source = Path(source_image).expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            args.extend([
                "--dgl-arg", f"input_image_path={source.as_posix()}",
                "--dgl-arg", f"strength={max(0.05, min(float(strength), 1.0)):.2f}",
            ])
        if progress:
            progress("Генерация выполняется на процессоре. На N150 это может занять много времени…")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = subprocess.run(
            args, cwd=DATA_DIR, text=True, capture_output=True,
            encoding="utf-8", errors="replace", timeout=3600,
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
