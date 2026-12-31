from __future__ import annotations


def search_web(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Optional web search. Search failures are raised to the caller."""
    query = " ".join(query.split()).strip()
    if not query:
        return []
    from ddgs import DDGS

    raw = DDGS(timeout=15).text(query, max_results=max_results)
    results = []
    for item in raw or []:
        title = str(item.get("title") or "").strip()
        body = str(item.get("body") or "").strip()
        href = str(item.get("href") or "").strip()
        if title and href:
            results.append({"title": title, "body": body, "url": href})
    return results[:max_results]
