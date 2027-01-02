from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AppCommand:
    name: str
    argument: str = ""


COMMAND_HELP = (
    "КОМАНДЫ ПОМОЩНИКА\n"
    "/help — список команд\n"
    "/overlay show — показать небольшую панель поверх окон\n"
    "/overlay hide — скрыть панель\n"
    "/overlay toggle — включить или выключить панель\n"
    "/overlay text ТЕКСТ — вывести свой текст поверх игры\n"
    "/screen mode — проверить тип окна игры\n"
    "/search ЗАПРОС или /ask ЗАПРОС — найти ответ в интернете\n"
    "/note ТЕКСТ — сохранить заметку\n\n"
    "Горячие клавиши Windows (можно переназначить в окне приложения): "
    "Ctrl+Shift+Q — открыть строку вопроса; Ctrl+Shift+V — начать/закончить голосовой запрос; "
    "Ctrl+Shift+O — показать/скрыть ответы; Ctrl+Shift+H — скрыть панель.\n"
    "То же самое можно написать обычной фразой: «покажи поверх игры», "
    "«скрой оверлей», «найди билд Ниндзя Наследие PvE», «проверь режим экрана». "
    "Вопросы о твоём профиле обрабатываются локально.\n"
    "Помощник не нажимает игровые клавиши, не двигает мышь и не управляет персонажем."
)


def _normalize(value: str) -> str:
    return " ".join(value.casefold().replace("ё", "е").split())


def parse_app_command(text: str) -> AppCommand | None:
    """Parse explicit assistant/UI commands; unknown text is left to the profile parser."""
    raw = text.strip()
    if not raw:
        return None

    normalized = _normalize(raw)
    if normalized in {"/help", "help", "помощь", "команды", "список команд"}:
        return AppCommand("help")

    if raw.startswith("/"):
        head, _, tail = raw.partition(" ")
        command = head.casefold()
        argument = tail.strip()
        if command in {"/search", "/ask"} and argument:
            return AppCommand("search", argument)
        if command == "/note" and argument:
            return AppCommand("note", argument)
        if command == "/screen" and _normalize(argument) in {"mode", "режим"}:
            return AppCommand("screen_mode")
        if command == "/overlay":
            subcommand, _, payload = argument.partition(" ")
            subcommand = subcommand.casefold()
            payload = payload.strip()
            if subcommand in {"show", "показать", "on"}:
                return AppCommand("overlay_show")
            if subcommand in {"hide", "скрыть", "off"}:
                return AppCommand("overlay_hide")
            if subcommand in {"toggle", "переключить"}:
                return AppCommand("overlay_toggle")
            if subcommand in {"text", "текст"} and payload:
                return AppCommand("overlay_text", payload)
        return AppCommand("unknown", raw)

    if normalized in {
        "показать поверх игры",
        "покажи поверх игры",
        "показ поверх игры",
        "включи оверлей",
        "покажи оверлей",
        "показать оверлей",
        "включить оверлей",
    }:
        return AppCommand("overlay_show")

    if normalized in {
        "скрыть поверх игры",
        "убрать поверх игры",
        "скрой оверлей",
        "выключи оверлей",
        "выключить оверлей",
    }:
        return AppCommand("overlay_hide")

    if normalized in {"переключить оверлей", "переключи оверлей"}:
        return AppCommand("overlay_toggle")

    text_match = re.match(r"^(?:поверх игры|оверлей)\s*[:=]\s*(.+)$", raw, re.IGNORECASE)
    if text_match:
        return AppCommand("overlay_text", text_match.group(1).strip())

    if normalized in {
        "режим экрана",
        "проверь режим экрана",
        "определи режим экрана",
        "какой режим экрана",
    }:
        return AppCommand("screen_mode")

    search_match = re.match(
        r"^(?:найди в интернете|поищи в интернете|найди(?: мне)?|поищи(?: мне)?|поиск)"
        r"\s*[:=]?\s*(.+)$",
        raw,
        re.IGNORECASE,
    )
    if search_match:
        return AppCommand("search", search_match.group(1).strip())

    return None


def is_general_question(text: str) -> bool:
    """Recognize natural questions and short guide/build queries for web search."""
    normalized = _normalize(text)
    if normalized.endswith("?"):
        return True
    if re.match(r"^(?:покажи|пришли|дай|составь|сделай|мне нужен|мне нужна|мне нужно)\b", normalized) and re.search(
        r"\b(?:билд|гайд|комбо|ротация|прокачка|фарм|кристаллы|артефакты|расходники)\b",
        normalized,
    ):
        return True
    return re.match(
        r"^(?:как|почему|где|когда|какой|какая|какие|что такое|зачем|чем|"
        r"можно ли|стоит ли|нужно ли|подскажи|расскажи|найди|поищи|"
        r"подбери|сравни|объясни|распиши|билд|гайд|гайды|комбо|ротация|"
        r"прокачка|фарм|кристаллы|артефакты|расходники)\b",
        normalized,
    ) is not None
