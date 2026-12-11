"""Optional internet search. Only used when the user explicitly enables it for a question."""

from dataclasses import dataclass


class WebSearchError(Exception):
    pass


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    snippet: str


def web_search(query: str, max_results: int) -> list[WebResult]:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    try:
        raw = DDGS(timeout=10).text(query, max_results=max_results)
    except DDGSException as e:
        if "no results" in str(e).lower():
            return []
        raise WebSearchError(str(e)) from e
    except Exception as e:
        raise WebSearchError(f"{type(e).__name__}: {e}") from e
    return [
        WebResult(title=r.get("title", "").strip(), url=r.get("href", ""), snippet=r.get("body", "").strip())
        for r in raw
        if r.get("body")
    ]
