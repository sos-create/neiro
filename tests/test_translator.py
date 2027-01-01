from __future__ import annotations

import sys
import types

import pytest

from neiro.translator import (
    OfflinePromptTranslator,
    TRANSLATOR_REVISION,
    TRANSLATOR_REPO,
    TRANSLATOR_THREADS,
)


def test_translator_is_stateless_and_uses_cpu_int8(monkeypatch, tmp_path):
    import neiro.translator as module

    instances = []
    batches = []

    class FakeTranslator:
        def __init__(self, model_dir, **kwargs):
            self.model_dir = model_dir
            self.kwargs = kwargs
            self.instance_number = len(instances) + 1
            instances.append(self)

        def translate_batch(self, inputs, **kwargs):
            batches.append((inputs, kwargs, self.instance_number))
            return [types.SimpleNamespace(hypotheses=[[f"translated-{self.instance_number}"]])]

    class FakeSentencePieceProcessor:
        def __init__(self, model_file):
            self.model_file = model_file

        def encode(self, text, out_type=str):
            assert out_type is str
            return [text, "</s>"]

        def decode(self, tokens):
            return f"English output {tokens[0]}"

    monkeypatch.setitem(
        sys.modules,
        "ctranslate2",
        types.SimpleNamespace(Translator=FakeTranslator),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentencepiece",
        types.SimpleNamespace(SentencePieceProcessor=FakeSentencePieceProcessor),
    )
    monkeypatch.setattr(module, "require_available_memory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(OfflinePromptTranslator, "prepare", lambda self, progress=None: tmp_path)

    translator = OfflinePromptTranslator(model_dir=tmp_path)
    first = translator.translate("Нарисуй взрослую женщину без одежды")
    second = translator.translate("Поменяй цвет волос на серебряный")

    assert first == "English output translated-1"
    assert second == "English output translated-2"
    assert len(instances) == 2  # A fresh inference instance for every prompt.
    assert batches[0][0] == [["Нарисуй взрослую женщину без одежды", "</s>"]]
    assert batches[1][0] == [["Поменяй цвет волос на серебряный", "</s>"]]
    assert batches[0][2] == 1
    assert batches[1][2] == 2
    for instance in instances:
        assert instance.kwargs["device"] == "cpu"
        assert instance.kwargs["compute_type"] == "int8"
        assert instance.kwargs["inter_threads"] == 1
        assert instance.kwargs["intra_threads"] == TRANSLATOR_THREADS
    for _inputs, kwargs, _instance_number in batches:
        assert kwargs["beam_size"] == 2
        assert kwargs["max_decoding_length"] == 512


def test_translator_rejects_empty_and_overlong_prompts(tmp_path):
    translator = OfflinePromptTranslator(model_dir=tmp_path)
    with pytest.raises(ValueError, match="Пустой запрос"):
        translator.translate("   ")
    with pytest.raises(ValueError, match="слишком длинный"):
        translator.translate("а" * 6001)


def test_translator_uses_pinned_opus_mt_model():
    assert TRANSLATOR_REPO == "gaudi/opus-mt-ru-en-ctranslate2"
    assert TRANSLATOR_REVISION == "d5c98dcc59a677e768e00ab6e29fbdea80a53729"
