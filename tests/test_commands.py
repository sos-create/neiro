from bdo_assistant.commands import RussianCommandProcessor
from bdo_assistant.storage import ProfileStore


def test_russian_profile_command_updates_multiple_fields() -> None:
    store = ProfileStore(":memory:")
    processor = RussianCommandProcessor(store)

    result = processor.process("Уровень 58, нахожусь в Медии, AP 240, DP 310, Наследие")
    profile = store.get_profile()

    assert "Профиль обновлён" in result.reply
    assert profile["level"] == 58
    assert profile["location"] == "Медии"
    assert profile["ap"] == 240
    assert profile["dp"] == 310
    assert profile["specialization"] == "Наследие"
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


def test_unstructured_text_is_saved_as_note() -> None:
    store = ProfileStore(":memory:")
    result = RussianCommandProcessor(store).process("Нужно позже изучить цепочку квестов")
    assert result.saved_as_note is True
    assert store.get_notes()[0]["content"] == "Нужно позже изучить цепочку квестов"
    store.close()
