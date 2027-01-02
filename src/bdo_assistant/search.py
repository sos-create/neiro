from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


def search_web(query: str, max_results: int = 5) -> list[SearchResult]:
    """Optional DuckDuckGo search. The app does not send screenshots or profile data."""
    query = query.strip()
    if not query:
        return []
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError(
            "Поиск не установлен. Выполни: pip install -e \".[search]\""
        ) from exc

    results: list[SearchResult] = []
    with DDGS(timeout=10) as ddgs:
        for item in ddgs.text(query, max_results=max(1, min(max_results, 10))):
            results.append(
                SearchResult(
                    title=str(item.get("title") or "Без заголовка"),
                    url=str(item.get("href") or ""),
                    snippet=str(item.get("body") or ""),
                )
            )
    return results
