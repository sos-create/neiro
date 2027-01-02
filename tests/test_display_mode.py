from bdo_assistant.display_mode import (
    WS_CAPTION,
    WS_MAXIMIZE,
    classify_window_geometry,
    is_bdo_game_window,
)


def test_full_monitor_popup_is_reported_as_fullscreen_sized_not_exclusive() -> None:
    assert (
        classify_window_geometry(
            (0, 0, 1920, 1080),
            (0, 0, 1920, 1080),
            0x80000000,
        )
        == "fullscreen_sized"
    )


def test_maximized_window_with_caption_is_still_windowed() -> None:
    assert (
        classify_window_geometry(
            (0, 0, 1920, 1040),
            (0, 0, 1920, 1080),
            WS_CAPTION | WS_MAXIMIZE,
        )
        == "maximized"
    )


def test_regular_window_is_classified_as_windowed() -> None:
    assert (
        classify_window_geometry(
            (100, 100, 1300, 800),
            (0, 0, 1920, 1080),
            WS_CAPTION,
        )
        == "windowed"
    )


def test_only_black_desert_titles_or_executables_match_game_window() -> None:
    assert is_bdo_game_window("Black Desert", "BlackDesert64.exe")
    assert is_bdo_game_window("", r"C:\\Games\\BlackDesert64.exe")
    assert is_bdo_game_window("Black Desert Online", "game.exe")
    assert not is_bdo_game_window("BDO build guide - Chrome", "chrome.exe")
    assert not is_bdo_game_window("Black Desert Online - Chrome", "chrome.exe")
    assert not is_bdo_game_window("Settings", "SystemSettings.exe")
