from bdo_assistant.worker import _screen_region


def test_screen_regions_are_classified() -> None:
    assert _screen_region(0.5, 0.05) == "верхняя панель"
    assert _screen_region(0.5, 0.95) == "нижняя панель"
    assert _screen_region(0.05, 0.5) == "левая часть"
    assert _screen_region(0.95, 0.5) == "правая часть"
    assert _screen_region(0.5, 0.5) == "центр"
