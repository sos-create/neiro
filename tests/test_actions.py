from bdo_assistant.actions import is_general_question, parse_app_command


def test_overlay_show_and_hide_commands() -> None:
    assert parse_app_command("/overlay show").name == "overlay_show"
    assert parse_app_command("покажи поверх игры").name == "overlay_show"
    assert parse_app_command("/overlay hide").name == "overlay_hide"
    assert parse_app_command("скрой оверлей").name == "overlay_hide"


def test_overlay_text_command_preserves_russian_payload() -> None:
    command = parse_app_command("/overlay text AP 285 · DP 340 · Наследие")
    assert command.name == "overlay_text"
    assert command.argument == "AP 285 · DP 340 · Наследие"


def test_screen_mode_help_search_and_note_commands() -> None:
    assert parse_app_command("/screen mode").name == "screen_mode"
    assert parse_app_command("проверь режим экрана").name == "screen_mode"
    assert parse_app_command("/help").name == "help"
    assert parse_app_command("/search билд Ниндзя").argument == "билд Ниндзя"
    assert parse_app_command("/ask билд Ниндзя Наследие PvE").argument == "билд Ниндзя Наследие PvE"
    assert parse_app_command("найди билд Ниндзя").argument == "билд Ниндзя"
    assert parse_app_command("поищи мне гайд").argument == "гайд"
    assert parse_app_command("/note изучить квесты").argument == "изучить квесты"


def test_unknown_text_is_not_mistaken_for_an_app_command() -> None:
    assert parse_app_command("Уровень 58, AP 240") is None
    assert parse_app_command("Как играть за Ниндзя?") is None


def test_natural_questions_and_short_build_queries_are_routed_to_search() -> None:
    assert is_general_question("Как играть за Ниндзя в BDO?")
    assert is_general_question("Почему не работает оверлей")
    assert is_general_question("Билд Ниндзя Наследие PvE")
    assert is_general_question("Подбери кристаллы для Ниндзя")
    assert is_general_question("Покажи билд Ниндзя Наследие")
    assert is_general_question("Мне нужен гайд по прокачке")
    assert not is_general_question("уровень 58, AP 240, DP 310")
    assert not is_general_question("Нужно позже изучить цепочку квестов")
