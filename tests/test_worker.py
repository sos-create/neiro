from bdo_assistant.worker import _screen_region


def test_screen_regions_are_classified() -> None:
    assert _screen_region(0.5, 0.05) == "верхняя панель"
    assert _screen_region(0.5, 0.95) == "нижняя панель"
    assert _screen_region(0.05, 0.5) == "левая часть"
    assert _screen_region(0.95, 0.5) == "правая часть"
    assert _screen_region(0.5, 0.5) == "центр"



def test_ocr_boxes_are_returned_with_text_and_screen_positions() -> None:
    from bdo_assistant.worker import extract_ocr_lines

    boxes = [
        [[10, 5], [30, 5], [30, 15], [10, 15]],
        [[70, 50], [95, 50], [95, 60], [70, 60]],
    ]
    lines = extract_ocr_lines(
        boxes,
        ["Уровень 58", "AP 240"],
        [0.98, 0.91],
        100,
        100,
    )

    assert lines[0]["text"] == "Уровень 58"
    assert lines[0]["region"] == "верхняя панель"
    assert lines[0]["x"] == 0.2
    assert lines[0]["y"] == 0.1
    assert lines[0]["confidence"] == 0.98
    assert lines[1]["text"] == "AP 240"
    assert lines[1]["region"] == "правая часть"


def test_ocr_boxes_handles_empty_results() -> None:
    from bdo_assistant.worker import extract_ocr_lines

    assert extract_ocr_lines(None, None, None, 1280, 720) == []
