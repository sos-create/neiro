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
    """Extract explicit profile facts from Russian text; never guesses missing values."""

    def __init__(self, store: ProfileStore) -> None:
        self.store = store

    @staticmethod
    def _first_int(text: str, patterns: tuple[str, ...]) -> int | None:
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return int(match.group(1))
        return None

    def process(self, text: str, source: str = "manual") -> CommandResult:
        original = text.strip()
        if not original:
            return CommandResult("Напиши команду или сведения о персонаже.")

        profile_updates: dict[str, object] = {}
        level = self._first_int(
            original,
            (
                r"(?:уровень|лвл|lvl)\s*[:=]?\s*(\d{1,3})",
                r"(\d{1,3})\s*(?:уровень|лвл|lvl)\b",
            ),
        )
        ap = self._first_int(original, (r"\bAP\b\s*[:=]?\s*(\d{1,4})", r"атака\s*[:=]?\s*(\d{1,4})"))
        dp = self._first_int(original, (r"\bDP\b\s*[:=]?\s*(\d{1,4})", r"защита\s*[:=]?\s*(\d{1,4})"))
        skill_points = self._first_int(
            original,
            (r"(?:очки навыков|skill points|sp)\s*[:=]?\s*(\d{1,6})",),
        )
        if level is not None:
            profile_updates["level"] = level
        if ap is not None:
            profile_updates["ap"] = ap
        if dp is not None:
            profile_updates["dp"] = dp
        if skill_points is not None:
            profile_updates["skill_points"] = skill_points

        specialization = re.search(r"\b(наследие|пробуждение)\b", original, re.IGNORECASE)
        if specialization:
            value = specialization.group(1).lower()
            profile_updates["specialization"] = "Наследие" if value == "наследие" else "Пробуждение"

        name_match = re.search(
            r"(?:имя персонажа|персонаж)\s*[:=]\s*([^,;\n]+)",
            original,
            flags=re.IGNORECASE,
        )
        if name_match:
            profile_updates["character_name"] = name_match.group(1).strip()

        location_match = re.search(
            r"(?:нахожусь\s+в|сейчас\s+в|локация\s*[:=])\s*([А-Яа-яЁёA-Za-z0-9 _-]+)",
            original,
            flags=re.IGNORECASE,
        )
        if location_match:
            location = location_match.group(1).strip()
            location = re.split(
                r"\s+(?=(?:уровень|лвл|lvl|AP|DP|атака|защита|очки навыков)\b)",
                location,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            if location:
                profile_updates["location"] = location[:120]

        changed: list[str] = []
        if profile_updates:
            changed.extend(self.store.update_profile(profile_updates, source=source))

        awakened_weapon = re.search(
            r"пробужд[её]нное\s+оружие\s*[:=]\s*([^,;\n]+)",
            original,
            flags=re.IGNORECASE,
        )
        if awakened_weapon:
            item = awakened_weapon.group(1).strip()
            self.store.set_equipment("Пробуждённое оружие", item)
            changed.append("экипировка: Пробуждённое оружие")
        else:
            base_weapon = re.search(
                r"(?:основное\s+)?оружие\s*[:=]\s*([^,;\n]+)",
                original,
                flags=re.IGNORECASE,
            )
            if base_weapon:
                item = base_weapon.group(1).strip()
                self.store.set_equipment("Основное оружие", item)
                changed.append("экипировка: Основное оружие")

        equipment_patterns = (
            ("Шлем", r"шлем\s*[:=]\s*([^,;\n]+)"),
            ("Броня", r"(?:броня|нагрудник)\s*[:=]\s*([^,;\n]+)"),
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
                self.store.set_equipment(slot, match.group(1).strip())
                changed.append("экипировка: " + slot)

        resource_match = re.search(
            r"(?:ресурс|материал)\s+(.+?)\s*[:=]\s*(\d+(?:[.,]\d+)?)\s*(шт\.?|ед\.?)?",
            original,
            flags=re.IGNORECASE,
        )
        if resource_match:
            amount = float(resource_match.group(2).replace(",", "."))
            unit = resource_match.group(3) or "шт."
            resource_name = resource_match.group(1).strip()
            self.store.set_resource(resource_name, amount, unit)
            changed.append("ресурс: " + resource_name)

        completed_match = re.search(
            r"(?:выполнил|завершил|сдал)\s+квест\s*[:«\"]?\s*([^»\"\n,;]+)",
            original,
            flags=re.IGNORECASE,
        )
        active_match = re.search(
            r"квест\s*[:=]\s*([^»\"\n,;]+)",
            original,
            flags=re.IGNORECASE,
        )
        if completed_match:
            quest_name = completed_match.group(1).strip()
            self.store.set_quest(quest_name, status="completed")
            changed.append("выполнен квест: " + quest_name)
        elif active_match:
            quest_name = active_match.group(1).strip()
            self.store.set_quest(quest_name, status="active")
            changed.append("текущий квест: " + quest_name)

        if changed:
            unique = list(dict.fromkeys(changed))
            return CommandResult("Профиль обновлён: " + ", ".join(unique) + ".", unique)

        self.store.add_note(original)
        return CommandResult(
            "Сохранил сообщение в заметки. Я не нашёл однозначных полей для автоматического обновления.",
            saved_as_note=True,
        )
