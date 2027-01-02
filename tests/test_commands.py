from bdo_assistant.commands import RussianCommandProcessor
from bdo_assistant.storage import ProfileStore


def test_russian_profile_command_updates_multiple_fields() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)

    result = processor.process("Уровень 58, нахожусь в Медии, AP 240, DP 310, я играю на Наследии")
    profile = store.get_profile()

    assert "Профиль обновлён" in result.reply
    assert profile["level"] == 58
    assert profile["location"] == "Медии"
    assert profile["ap"] == 240
    assert profile["dp"] == 310
    assert profile["specialization"] == "Наследие"
    store.close()


def test_natural_russian_variants_are_understood() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)

    processor.process("Мне 59 уровень, я в Кальфеоне, 245 ап и 315 дп")
    profile = store.get_profile()

    assert profile["level"] == 59
    assert profile["location"] == "Кальфеоне"
    assert profile["ap"] == 245
    assert profile["dp"] == 315
    store.close()


def test_command_updates_equipment_and_resource() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)

    processor.process("оружие: Кзарка, ресурс Чёрный камень: 125")
    equipment = store.get_equipment()
    resources = store.get_resources()

    assert any(item["item_name"] == "Кзарка" for item in equipment)
    assert resources[0]["name"] == "Чёрный камень"
    assert resources[0]["amount"] == 125
    store.close()


def test_processor_answers_question_from_saved_profile() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)
    processor.process("Уровень 58, нахожусь в Медии, AP 240, DP 310")
    result = processor.process("Покажи мой профиль персонажа")

    assert "Уровень: 58" in result.reply
    assert "Локация: Медии" in result.reply
    assert "AP: 240" in result.reply
    store.close()


def test_processor_answers_equipment_and_resource_questions() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)
    processor.process("оружие: Кзарка, ресурс Чёрный камень: 125")
    gear_answer = processor.process("Покажи мою экипировку")
    resource_answer = processor.process("Сколько у меня ресурсов?")

    assert "Кзарка" in gear_answer.reply
    assert "Чёрный камень: 125" in resource_answer.reply
    store.close()


def test_unstructured_text_is_saved_as_note() -> None:
    store = ProfileStore(":memory:")
    text = "Нужно позже изучить цепочку квестов"
    result = RussianCommandProcessor(store).process(text)
    assert result.saved_as_note is True
    assert store.get_notes()[0]["content"] == text
    store.close()



def test_specialization_russian_case_forms_are_understood() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)

    processor.process("Играю на пробуждении")
    assert store.get_profile()["specialization"] == "Пробуждение"

    processor.process("Теперь выбрал наследием играть")
    assert store.get_profile()["specialization"] == "Наследие"
    store.close()


def test_saved_profile_question_does_not_create_a_note() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)
    processor.process("Уровень 58, AP 240")
    result = processor.answer_saved_question("Какой у меня уровень?")

    assert result is not None
    assert "Уровень: 58" in result.reply
    assert store.get_notes() == []
    store.close()


def test_explicit_note_never_changes_character_profile() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)

    result = processor.save_note("Уровень 58, AP 240 — проверить позже")

    assert result.saved_as_note is True
    assert store.get_notes()[0]["content"] == "Уровень 58, AP 240 — проверить позже"
    assert store.get_profile()["level"] is None
    assert store.get_profile()["ap"] is None
    store.close()
