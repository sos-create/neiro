from bdo_assistant.hotkeys import DEFAULT_HOTKEYS


def test_default_hotkeys_are_unique_and_cover_input_voice_and_overlay() -> None:
    names = [item.name for item in DEFAULT_HOTKEYS]
    labels = [item.label for item in DEFAULT_HOTKEYS]

    assert names == ["show_input", "toggle_voice", "toggle_overlay", "hide_overlay"]
    assert len(labels) == len(set(labels))
    assert labels == [
        "Ctrl+Alt+Space",
        "Ctrl+Alt+V",
        "Ctrl+Alt+O",
        "Ctrl+Alt+H",
    ]
    assert len({item.virtual_key for item in DEFAULT_HOTKEYS}) == len(DEFAULT_HOTKEYS)
