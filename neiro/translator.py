from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Callable

from .engines import _download
from .paths import BUNDLED_MODELS_DIR, MODELS_DIR
from .safety import require_available_memory

Progress = Callable[[str], None]

# Dedicated Russian -> English neural machine translation model.
# The pinned Hugging Face revision prevents silent model changes between builds.
TRANSLATOR_REPO = "gaudi/opus-mt-ru-en-ctranslate2"
TRANSLATOR_REVISION = "d5c98dcc59a677e768e00ab6e29fbdea80a53729"
TRANSLATOR_DIRNAME = "translator"
TRANSLATOR_MODEL_URL = (
    f"https://huggingface.co/{TRANSLATOR_REPO}/resolve/{TRANSLATOR_REVISION}"
)
TRANSLATOR_FILES = {
    "model.bin": "40e9ac681e5acba38d376d0c38e546e1a55c56714cdb0111f07a8842dad3680f",
    "source.spm": "745998e51ba5b058e38b7ac7765c25c43ed5c1c39cc92b27163b9b2e323c9d7c",
    "target.spm": "16bebef1389a0b8ab452772c4e35b9e605e5713f8ac7baa71ca701394eaa086d",
    # These small text files are fetched from the same immutable revision.
    "config.json": None,
    "shared_vocabulary.json": None,
    "generation_config.json": None,
    "tokenizer_config.json": None,
    "vocab.json": None,
}
TRANSLATOR_REQUIRED_FILES = tuple(TRANSLATOR_FILES)
TRANSLATOR_THREADS = 2
TRANSLATOR_MIN_FREE_RAM_GIB = 0.9
MAX_TRANSLATION_INPUT_CHARS = 6000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OfflinePromptTranslator:
    """Stateless Russian-to-English MT for image prompts; no chat history is retained."""

    def __init__(self, model_dir: str | Path | None = None):
        if model_dir is not None:
            self.model_dir = Path(model_dir).expanduser().resolve()
        else:
            bundled = BUNDLED_MODELS_DIR / TRANSLATOR_DIRNAME
            if all((bundled / name).is_file() for name in TRANSLATOR_REQUIRED_FILES):
                self.model_dir = bundled
            else:
                self.model_dir = MODELS_DIR / TRANSLATOR_DIRNAME

    def prepare(self, progress: Progress | None = None) -> Path:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        for filename, expected_sha in TRANSLATOR_FILES.items():
            destination = self.model_dir / filename
            valid = destination.is_file()
            if valid and expected_sha:
                valid = _sha256(destination).lower() == expected_sha
                if not valid:
                    destination.unlink(missing_ok=True)
            if not valid:
                if progress:
                    progress(f"Загружаю переводчик Opus-MT: {filename}…")
                _download(
                    f"{TRANSLATOR_MODEL_URL}/{filename}",
                    destination,
                    expected_sha,
                    progress,
                )
        missing = [name for name in TRANSLATOR_REQUIRED_FILES if not (self.model_dir / name).is_file()]
        if missing:
            raise RuntimeError("Неполная модель перевода: " + ", ".join(missing))
        if (self.model_dir / "model.bin").stat().st_size < 100 * 1024 * 1024:
            raise RuntimeError("Файл модели Opus-MT слишком мал или повреждён.")
        return self.model_dir

    def translate(self, source_text: str, progress: Progress | None = None) -> str:
        text = source_text.strip()
        if not text:
            raise ValueError("Пустой запрос для перевода.")
        if len(text) > MAX_TRANSLATION_INPUT_CHARS:
            raise ValueError(
                f"Запрос слишком длинный для перевода ({len(text)} символов; "
                f"максимум {MAX_TRANSLATION_INPUT_CHARS})."
            )

        require_available_memory(
            "перевод русского запроса для генератора",
            TRANSLATOR_MIN_FREE_RAM_GIB,
        )
        model_dir = self.prepare(progress)
        if progress:
            progress("Перевожу запрос отдельной моделью Opus-MT (русский → английский)…")

        # Imports stay local so the main chat and image editor can start without
        # loading the translation runtime until a Russian prompt is submitted.
        try:
            import ctranslate2
            import sentencepiece as spm
        except ImportError as exc:
            raise RuntimeError(
                "Не установлен CPU-переводчик Opus-MT. Переустанови Neiro последней сборкой."
            ) from exc

        translator = None
        source_tokenizer = None
        target_tokenizer = None
        try:
            translator = ctranslate2.Translator(
                str(model_dir),
                device="cpu",
                compute_type="int8",
                inter_threads=1,
                intra_threads=TRANSLATOR_THREADS,
            )
            source_tokenizer = spm.SentencePieceProcessor(
                model_file=str(model_dir / "source.spm")
            )
            target_tokenizer = spm.SentencePieceProcessor(
                model_file=str(model_dir / "target.spm")
            )
            source_tokens = source_tokenizer.encode(text, out_type=str)
            # MarianTokenizer adds the source EOS token; the CTranslate2 config
            # explicitly sets add_source_eos=false, so reproduce that step here.
            source_tokens.append("</s>")
            if not source_tokens:
                raise RuntimeError("Не удалось разбить русский запрос на токены.")
            result = translator.translate_batch(
                [source_tokens],
                beam_size=2,
                max_decoding_length=512,
            )
            if not result or not result[0].hypotheses or not result[0].hypotheses[0]:
                raise RuntimeError("Модель Opus-MT вернула пустой перевод.")
            translated = target_tokenizer.decode(result[0].hypotheses[0]).strip()
            if not translated:
                raise RuntimeError("Модель Opus-MT вернула пустой текст после декодирования.")
            return translated
        finally:
            # Release the 153 MB translation model before loading the image model.
            del target_tokenizer
            del source_tokenizer
            del translator
            gc.collect()
