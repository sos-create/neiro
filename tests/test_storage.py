from bdo_assistant.storage import ProfileStore


def test_profile_updates_and_history() -> None:
    store = ProfileStore(":memory:")
    changed = store.update_profile(
        {"level": 58, "ap": 240, "dp": 310, "specialization": "Наследие"}
    )
    profile = store.get_profile()

    assert set(changed) == {"level", "ap", "dp", "specialization"}
    assert profile["level"] == 58
    assert profile["ap"] == 240
    assert profile["dp"] == 310
    assert profile["specialization"] == "Наследие"
    assert len(store.get_history()) == 4
    store.close()


def test_equipment_resources_quests_and_notes() -> None:
    store = ProfileStore(":memory:")
    store.set_equipment("Основное оружие", "Кзарка")
    store.set_resource("Чёрный камень", 125)
    store.set_quest("Цепочка Медии", status="active")
    note_id = store.add_note("Нужно проверить награду после задания.")

    assert store.get_equipment()[0]["item_name"] == "Кзарка"
    assert store.get_resources()[0]["amount"] == 125
    assert store.get_quests()[0]["status"] == "active"
    assert store.get_notes()[0]["id"] == note_id
    store.close()


def test_profile_rejects_unreasonable_values() -> None:
    store = ProfileStore(":memory:")
    try:
        store.update_profile({"level": 999})
    except ValueError as exc:
        assert "between" in str(exc)
    else:
        raise AssertionError("Out-of-range level must be rejected")
    store.close()
