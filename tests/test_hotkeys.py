import ctypes
import json

import pytest

from bdo_assistant import hotkeys as hotkey_module
from bdo_assistant.hotkeys import (
    DEFAULT_HOTKEYS,
    HOTKEY_NAMES,
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    WM_HOTKEY,
    GlobalHotkeys,
    _HotkeyMessage,
    load_hotkey_settings,
    parse_hotkey_sequence,
    save_hotkey_settings,
    validate_hotkeys,
)


def test_default_hotkeys_are_short_memorable_and_unique() -> None:
    names = [item.name for item in DEFAULT_HOTKEYS]
    labels = [item.label for item in DEFAULT_HOTKEYS]

    assert names == list(HOTKEY_NAMES)
    assert labels == [
        "Ctrl+Shift+Q",
        "Ctrl+Shift+V",
        "Ctrl+Shift+O",
        "Ctrl+Shift+H",
    ]
    assert [item.virtual_key for item in DEFAULT_HOTKEYS] == [
        ord("Q"),
        ord("V"),
        ord("O"),
        ord("H"),
    ]
    assert len({item.virtual_key for item in DEFAULT_HOTKEYS}) == len(DEFAULT_HOTKEYS)
    assert (MOD_CONTROL | MOD_SHIFT) & MOD_ALT == 0


@pytest.mark.parametrize("sequence", ["Ctrl+Shift+Q", "Shift+Ctrl+9", "Ctrl+Shift+A"])
def test_parser_accepts_only_one_ctrl_shift_letter_or_digit(sequence: str) -> None:
    parsed = parse_hotkey_sequence("show_input", sequence)
    assert parsed.label == "Ctrl+Shift+" + sequence.split("+")[-1].upper()
    assert parsed.virtual_key == ord(sequence.split("+")[-1].upper())


@pytest.mark.parametrize(
    "sequence",
    [
        "",
        "Q",
        "Ctrl+Q",
        "Ctrl+Alt+Q",
        "Alt+Shift+Q",
        "Ctrl+Shift+F1",
        "Ctrl+Shift+Insert",
        "Ctrl+Shift+Win",
        "Ctrl+Shift+QQ",
        "Ctrl+Shift+?",
    ],
)
def test_parser_rejects_unsafe_or_unsupported_sequences(sequence: str) -> None:
    with pytest.raises(ValueError):
        parse_hotkey_sequence("show_input", sequence)


def test_validate_hotkeys_rejects_duplicate_bindings() -> None:
    duplicate = list(DEFAULT_HOTKEYS)
    duplicate[1] = parse_hotkey_sequence("toggle_voice", "Ctrl+Shift+Q")
    with pytest.raises(ValueError, match="одно и то же"):
        validate_hotkeys(duplicate)


def test_settings_are_saved_and_loaded_from_app_data(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(hotkey_module, "app_data_dir", lambda: tmp_path)
    custom = list(DEFAULT_HOTKEYS)
    custom[0] = parse_hotkey_sequence("show_input", "Ctrl+Shift+1")

    save_hotkey_settings(custom)
    raw = json.loads((tmp_path / "hotkeys.json").read_text(encoding="utf-8"))

    assert raw["show_input"] == "Ctrl+Shift+1"
    assert load_hotkey_settings() == tuple(custom)


def test_invalid_saved_settings_fall_back_to_defaults(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(hotkey_module, "app_data_dir", lambda: tmp_path)
    (tmp_path / "hotkeys.json").write_text(
        '{"show_input":"Ctrl+Alt+Q"}',
        encoding="utf-8",
    )
    assert load_hotkey_settings() == DEFAULT_HOTKEYS


def test_registered_hotkey_message_calls_matching_handler() -> None:
    called: list[str] = []
    manager = GlobalHotkeys({"show_input": lambda: called.append("input")})
    manager._registered_hotkeys = {1: DEFAULT_HOTKEYS[0]}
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
