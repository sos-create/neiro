from __future__ import annotations

import re
from dataclasses import dataclass, field

from .storage import ProfileStore


@dataclass
class CommandResult:
    reply: str
    changed: list[str] = field(default_factory=list)
    saved_as_note: bool = False


class RussianCommandProcessor:
    """Parse common Russian profile commands and answer questions from saved data.

    The parser is deliberately conservative: ambiguous text is saved as a note,
    never converted into a guessed character value.
    """

    def __init__(self, store: ProfileStore) -> None:
        self.store = store

    @staticmethod
    def _normalized(text: str) -> str:
        return text.casefold().replace("ё", "е")

    @staticmethod
    def _first_int(text: str, patterns: tuple[str, ...]) -> int | None:
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return int(match.group(1))
        return None

    @staticmethod
    def _clean_value(value: str, limit: int = 120) -> str:
        value = re.split(
            r"\s+(?=(?:уровень|лвл|lvl|AP|DP|SP|атака|защита|очки навыков)\b)",
            value,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        return value.strip(" \t\r\n.,;:!?")[:limit]

    def save_note(self, text: str) -> CommandResult:
        """Save explicit note text without interpreting it as character data."""
        content = text.strip()
        if not content:
            return CommandResult("Укажи текст после команды /note.")
        self.store.add_note(content)
        return CommandResult("Заметка сохранена.", saved_as_note=True)

    def _answer_saved_question(self, text: str) -> str | None:
        normalized = self._normalized(text)
        question_like = any(
            token in normalized
            for token in ("покажи", "сколько", "какой", "какие", "что у меня", "мои ", "мой ", "расскажи", "есть ли")
        )
        if not question_like:
            return None

        if any(word in normalized for word in ("экипиров", "доспех", "оружие", "брон")):
            equipment = self.store.get_equipment()
            if not equipment:
                return "В памяти пока нет экипировки. Сообщи предметы, например: «оружие: Кзарка, шлем: Грифа»."
            return "Твоя экипировка:\n" + "\n".join(
                f"• {item['slot']}: {item['item_name']}" for item in equipment
            )

        if any(word in normalized for word in ("ресурс", "материал", "камней", "осколков", "слитков")):
            resources = self.store.get_resources()
            if not resources:
                return "В памяти пока нет ресурсов. Добавляй их так: «ресурс Чёрный камень: 125»."
            return "Записанные ресурсы:\n" + "\n".join(
                f"• {item['name']}: {item['amount']:g} {item['unit']}" for item in resources
            )

        if any(word in normalized for word in ("квест", "задан")):
            quests = self.store.get_quests()
            if not quests:
                return "В памяти пока нет квестов. Текущий квест можно записать командой «квест: название»."
            return "Твои квесты:\n" + "\n".join(
                f"• {item['name']}: {item['status']}" + (f" — награда: {item['reward']}" if item["reward"] else "")
                for item in quests
            )

        if (
            any(
                word in normalized
                for word in ("профил", "персонаж", "характерист", "стат", "уровен", "атак", "защит")
            )
            or re.search(r"\b(?:ap|dp)\b", normalized)
        ):
            profile = self.store.get_profile()
            labels = (
                ("character_name", "Имя"),
                ("game_class", "Класс"),
                ("specialization", "Специализация"),
                ("level", "Уровень"),
                ("location", "Локация"),
                ("ap", "AP"),
                ("dp", "DP"),
                ("skill_points", "Очки навыков"),
            )
            lines = [
                f"• {label}: {profile.get(field) if profile.get(field) not in (None, '') else 'не указано'}"
                for field, label in labels
            ]
            return "Текущий профиль персонажа:\n" + "\n".join(lines)

        if any(word in normalized for word in ("истор", "изменен")):
            history = self.store.get_history(12)
            if not history:
                return "История пока пуста."
            return "Последние изменения:\n" + "\n".join(
                f"• {row['category']} / {row['field']}: {row['old_value'] or '—'} → {row['new_value'] or '—'}"
                for row in history
            )
        return None

    def answer_saved_question(self, text: str) -> CommandResult | None:
        """Return an answer from the local character notebook without saving the question."""
        answer = self._answer_saved_question(text)
        return CommandResult(answer) if answer is not None else None

    def process(self, text: str, source: str = "manual") -> CommandResult:
        original = text.strip()
        if not original:
            return CommandResult("Напиши команду или сведения о персонаже.")

        saved_answer = self.answer_saved_question(original)
        if saved_answer is not None:
            return saved_answer

        profile_updates: dict[str, object] = {}
        level = self._first_int(
            original,
            (
                r"(?:уровень|лвл|lvl)\s*[:=]?\s*(\d{1,3})",
                r"(\d{1,3})\s*(?:уровень|уровня|лвл|lvl)\b",
                r"(?:мой уровень|мне)\s*[:=]?\s*(\d{1,3})\b",
            ),
        )
        ap = self._first_int(
            original,
            (
                r"\bAP\b\s*[:=]?\s*(\d{1,4})",
                r"(\d{1,4})\s*(?:AP|ап)\b",
                r"атак[аеиуой]\s*[:=]?\s*(\d{1,4})",
            ),
        )
        dp = self._first_int(
            original,
            (
                r"\bDP\b\s*[:=]?\s*(\d{1,4})",
                r"(\d{1,4})\s*(?:DP|дп)\b",
                r"защит[аыуой]\s*[:=]?\s*(\d{1,4})",
            ),
        )
        skill_points = self._first_int(
            original,
            (
                r"(?:очки навыков|очки умений|skill points|sp)\s*[:=]?\s*(\d{1,6})",
                r"(\d{1,6})\s*(?:очков навыков|очко навыков)\b",
            ),
        )
        if level is not None:
            profile_updates["level"] = level
        if ap is not None:
            profile_updates["ap"] = ap
        if dp is not None:
            profile_updates["dp"] = dp
        if skill_points is not None:
            profile_updates["skill_points"] = skill_points

        normalized = self._normalized(original)
        explicit_specialization = any(
            marker in normalized
            for marker in ("играю", "выбрал", "специализация", "мой класс", "я на", "у меня")
        )
        heritage_mentioned = re.search(r"\bнаследи\w*\b", normalized) is not None
        awakening_mentioned = re.search(r"\bпробуждени\w*\b", normalized) is not None
        exact_specialization = normalized.strip(" .,!") in {
            "наследие", "наследии", "наследием", "пробуждение", "пробуждении", "пробуждением"
        }

        if heritage_mentioned and (explicit_specialization or exact_specialization):
            profile_updates["specialization"] = "Наследие"
        elif awakening_mentioned and (explicit_specialization or exact_specialization):
            profile_updates["specialization"] = "Пробуждение"

        name_match = re.search(
            r"(?:имя персонажа|персонаж)\s*[:=]\s*([^,;\n]+)",
            original,
            flags=re.IGNORECASE,
        )
        if name_match:
            profile_updates["character_name"] = self._clean_value(name_match.group(1), 80)

        location_match = re.search(
            r"(?:нахожусь\s+в|сейчас\s+в|я\s+в|локация\s*[:=])\s*([^,;\n.]+)",
            original,
            flags=re.IGNORECASE,
        )
        if location_match:
            location = self._clean_value(location_match.group(1))
            if location:
                profile_updates["location"] = location

        changed: list[str] = []
        if profile_updates:
            changed.extend(self.store.update_profile(profile_updates, source=source))

        awakened_weapon = re.search(
            r"пробужд[её]нное\s+оружие\s*[:=]\s*([^,;\n]+)",
            original,
            flags=re.IGNORECASE,
        )
        if awakened_weapon:
            self.store.set_equipment("Пробуждённое оружие", self._clean_value(awakened_weapon.group(1), 160))
            changed.append("экипировка: Пробуждённое оружие")
        else:
            base_weapon = re.search(
                r"(?:основное\s+)?оружие\s*[:=]\s*([^,;\n]+)",
                original,
                flags=re.IGNORECASE,
            )
            if base_weapon:
                self.store.set_equipment("Основное оружие", self._clean_value(base_weapon.group(1), 160))
                changed.append("экипировка: Основное оружие")

        equipment_patterns = (
            ("Шлем", r"шлем\s*[:=]\s*([^,;\n]+)"),
            ("Броня", r"(?:броня|нагрудник|доспехи)\s*[:=]\s*([^,;\n]+)"),
            ("Перчатки", r"перчатки\s*[:=]\s*([^,;\n]+)"),
            ("Обувь", r"(?:ботинки|обувь)\s*[:=]\s*([^,;\n]+)"),
            ("Ожерелье", r"ожерелье\s*[:=]\s*([^,;\n]+)"),
            ("Пояс", r"пояс\s*[:=]\s*([^,;\n]+)"),
            ("Кольцо", r"кольцо\s*[:=]\s*([^,;\n]+)"),
            ("Серьги", r"серьги\s*[:=]\s*([^,;\n]+)"),
        )
        for slot, pattern in equipment_patterns:
            match = re.search(pattern, original, flags=re.IGNORECASE)
            if match:
                self.store.set_equipment(slot, self._clean_value(match.group(1), 160))
                changed.append("экипировка: " + slot)

        resource_match = re.search(
            r"(?:ресурс|материал)\s+(.+?)\s*[:=]\s*(\d+(?:[.,]\d+)?)\s*(шт\.?|ед\.?)?",
            original,
            flags=re.IGNORECASE,
        )
        if resource_match:
            amount = float(resource_match.group(2).replace(",", "."))
            unit = resource_match.group(3) or "шт."
            resource_name = self._clean_value(resource_match.group(1))
            self.store.set_resource(resource_name, amount, unit)
            changed.append("ресурс: " + resource_name)

        completed_match = re.search(
            r"(?:выполнил|выполнила|завершил|завершила|сдал|сдала)\s+квест\s*[:«\"]?\s*([^»\"\n,;]+)",
            original,
            flags=re.IGNORECASE,
        )
        active_match = re.search(
            r"(?:текущий\s+квест|квест)\s*[:=]\s*([^»\"\n,;]+)",
            original,
            flags=re.IGNORECASE,
        )
        if completed_match:
            quest_name = self._clean_value(completed_match.group(1), 180)
            self.store.set_quest(quest_name, status="completed")
            changed.append("выполнен квест: " + quest_name)
        elif active_match:
            quest_name = self._clean_value(active_match.group(1), 180)
            self.store.set_quest(quest_name, status="active")
            changed.append("текущий квест: " + quest_name)

        if changed:
            unique = list(dict.fromkeys(changed))
            return CommandResult("Профиль обновлён: " + ", ".join(unique) + ".", unique)

        self.store.add_note(original)
        return CommandResult(
            "Сохранил сообщение в заметки. Для обновления конкретных полей лучше указывать "
            "значение рядом с названием: «уровень 58, AP 240, DP 310, локация: Медия».",
            saved_as_note=True,
        )
