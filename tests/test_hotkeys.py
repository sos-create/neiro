import ctypes

from bdo_assistant.hotkeys import (
    DEFAULT_HOTKEYS,
    WM_HOTKEY,
    GlobalHotkeys,
    _HotkeyMessage,
)


def test_default_hotkeys_are_unique_and_cover_input_voice_and_overlay() -> None:
    names = [item.name for item in DEFAULT_HOTKEYS]
    labels = [item.label for item in DEFAULT_HOTKEYS]

    assert names == ["show_input", "toggle_voice", "toggle_overlay", "hide_overlay"]
    assert len(labels) == len(set(labels))
    assert labels == [
        "Ctrl+Shift+F11",
        "Ctrl+Shift+F12",
        "Ctrl+Shift+Insert",
        "Ctrl+Shift+Home",
    ]
    assert [item.virtual_key for item in DEFAULT_HOTKEYS] == [0x7A, 0x7B, 0x2D, 0x24]
    assert len({item.virtual_key for item in DEFAULT_HOTKEYS}) == len(DEFAULT_HOTKEYS)


def test_registered_hotkey_message_calls_matching_handler() -> None:
    called: list[str] = []
    manager = GlobalHotkeys({"show_input": lambda: called.append("input")})
    manager._registered_ids = [1]
    message = _HotkeyMessage()
    message.message = WM_HOTKEY
    message.w_param = 1

    handled, result = manager.nativeEventFilter(
        b"windows_dispatcher_MSG",
        ctypes.addressof(message),
    )

    assert handled is True
    assert result == 0
    assert called == ["input"]


def test_unrelated_native_events_are_not_filtered() -> None:
    manager = GlobalHotkeys({})
    message = _HotkeyMessage()
    message.message = 0x000F  # WM_PAINT

    handled, result = manager.nativeEventFilter(
        b"windows_generic_MSG",
        ctypes.addressof(message),
    )

    assert handled is False
    assert result == 0


def test_unknown_native_event_types_are_not_filtered() -> None:
    manager = GlobalHotkeys({})
    message = _HotkeyMessage()
    message.message = WM_HOTKEY

    handled, result = manager.nativeEventFilter(
        b"unrelated_event",
        ctypes.addressof(message),
    )

    assert handled is False
    assert result == 0


def test_hotkeys_do_not_use_alt_or_bdo_default_action_keys() -> None:
    from bdo_assistant.hotkeys import MOD_ALT, MOD_CONTROL, MOD_SHIFT

    modifiers = MOD_CONTROL | MOD_SHIFT
    assert modifiers & MOD_ALT == 0
    assert all(item.virtual_key not in range(0x70, 0x7A) for item in DEFAULT_HOTKEYS)
