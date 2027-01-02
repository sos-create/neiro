from bdo_assistant.hotkeys import DEFAULT_HOTKEYS


def test_default_hotkeys_are_unique_and_cover_input_voice_and_overlay() -> None:
    names = [item.name for item in DEFAULT_HOTKEYS]
    labels = [item.label for item in DEFAULT_HOTKEYS]

    assert names == ["show_input", "toggle_voice", "toggle_overlay", "hide_overlay"]
    assert len(labels) == len(set(labels))
    assert labels == [
        "Ctrl+Shift+Space",
        "Ctrl+Shift+V",
        "Ctrl+Shift+O",
        "Ctrl+Shift+H",
    ]
    assert len({item.virtual_key for item in DEFAULT_HOTKEYS}) == len(DEFAULT_HOTKEYS)
