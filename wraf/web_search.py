from __future__ import annotations

import datetime
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol

from .utils import atomic_write_json, env_optional, env_str

_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
_RATE_LIMIT_SECONDS = 1.0


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class WebSearchTool(Protocol):
    """Swappable literature search interface."""

    def search(self, query: str, n: int = 5) -> list[SearchResult]: ...


def _decorate_query(query: str, domain_hint: str = "") -> str:
    """Ground a query in the task's domain by prepending ``domain_hint``.

    With no hint the query is passed through untouched — WRAF assumes nothing
    about the task's domain.
    """
    hint = (domain_hint or "").strip()
    if not hint or hint.lower() in query.lower():
        return query
    return f"{hint} {query}"


class _DuckDuckGoParser(HTMLParser):
    """Extract result titles, links, and snippets from DDG HTML output."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[SearchResult] = []
        self._mode: str | None = None
        self._href: str = ""
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {k: (v or "") for k, v in attrs}
        classes = attr.get("class", "")
        if tag == "a" and "result__a" in classes:
            self._mode = "title"
            self._href = attr.get("href", "")
            self._title_parts = []
        elif "result__snippet" in classes:
            self._mode = "snippet"
            self._snippet_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._mode == "title":
            title = "".join(self._title_parts).strip()
            url = _clean_ddg_url(self._href)
            if title and url:
                self.results.append(SearchResult(title=title, url=url, snippet=""))
            self._mode = None
        elif self._mode == "snippet" and tag in {"a", "div", "td"}:
            snippet = "".join(self._snippet_parts).strip()
            if snippet and self.results and not self.results[-1].snippet:
                self.results[-1].snippet = snippet
            self._mode = None

    def handle_data(self, data: str) -> None:
        if self._mode == "title":
            self._title_parts.append(data)
        elif self._mode == "snippet":
            self._snippet_parts.append(data)


def _clean_ddg_url(href: str) -> str:
    """Resolve DuckDuckGo redirect links (//duckduckgo.com/l/?uddg=...)."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        params = urllib.parse.parse_qs(parsed.query)
        target = params.get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return href


class _RateLimited:
    """Shared 1-second rate limiter for outbound search calls."""

    def __init__(self, min_interval: float = _RATE_LIMIT_SECONDS) -> None:
        self._min_interval = min_interval
        self._last_call = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call = time.monotonic()


class DuckDuckGoSearch:
    """Scrapes DuckDuckGo HTML results. No API key required."""

    def __init__(self, timeout: float = 15.0, domain_hint: str = "") -> None:
        self.timeout = float(timeout)
        self.domain_hint = domain_hint
        self._limiter = _RateLimited()

    def search(self, query: str, n: int = 5) -> list[SearchResult]:
        self._limiter.wait()
        decorated = _decorate_query(query, self.domain_hint)
        data = urllib.parse.urlencode({"q": decorated}).encode("utf-8")
        request = urllib.request.Request(
            "https://html.duckduckgo.com/html/",
            data=data,
            headers={"User-Agent": _USER_AGENT},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", errors="ignore")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[search] duckduckgo failed for {decorated!r}: {exc}")
            return []

        parser = _DuckDuckGoParser()
        parser.feed(body)
        results = parser.results[:n]
        print(f"[search] ddg query={decorated!r} hits={len(results)}")
        return results


class SerpAPISearch:
    """Search via SerpAPI (used when WRAF_SERP_API_KEY is set)."""

    def __init__(self, api_key: str, timeout: float = 15.0, domain_hint: str = "") -> None:
        self.api_key = api_key
        self.timeout = float(timeout)
        self.domain_hint = domain_hint
        self._limiter = _RateLimited()

    def search(self, query: str, n: int = 5) -> list[SearchResult]:
        self._limiter.wait()
        decorated = _decorate_query(query, self.domain_hint)
        params = urllib.parse.urlencode(
            {"engine": "google", "q": decorated, "num": n, "api_key": self.api_key}
        )
        request = urllib.request.Request(
            f"https://serpapi.com/search.json?{params}",
            headers={"User-Agent": _USER_AGENT},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"[search] serpapi failed for {decorated!r}: {exc}")
            return []

        results = []
        for item in payload.get("organic_results", [])[:n]:
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                )
            )
        print(f"[search] serpapi query={decorated!r} hits={len(results)}")
        return results


@dataclass
class CostTracker:
    """Tracks Perplexity Search API spend and persists it atomically.

    State lives in ``{workspace}/perplexity_spend.json`` as
    ``{calls, estimated_cost_usd, last_updated}`` and is reloaded on init so
    spend survives restarts. Perplexity bills a flat ``cost_per_call`` per
    request (no token cost).
    """

    workspace: str | Path
    cost_per_call: float = 0.005
    budget_usd: float = 5.0
    calls: int = 0
    estimated_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        self._load()

    @property
    def spend_path(self) -> Path:
        return Path(self.workspace) / "perplexity_spend.json"

    def _load(self) -> None:
        path = self.spend_path
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        self.calls = int(data.get("calls", 0))
        self.estimated_cost_usd = float(data.get("estimated_cost_usd", 0.0))

    def over_budget(self) -> bool:
        """True once spend would meet or exceed the configured budget."""
        return self.calls * self.cost_per_call >= self.budget_usd

    def record_call(self) -> None:
        self.calls += 1
        self.estimated_cost_usd = round(self.calls * self.cost_per_call, 6)
        self._persist()

    def snapshot(self) -> dict:
        return {
            "calls": self.calls,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }

    def _persist(self) -> None:
        payload = {
            "calls": self.calls,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "last_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        try:
            atomic_write_json(self.spend_path, payload)
        except OSError as exc:
            print(f"[search] could not persist perplexity spend: {exc}")


class PerplexitySearch:
    """Literature search via the Perplexity Search API (POST /search).

    Uses ONLY the dedicated Search endpoint (never the Sonar/Reasoning chat
    models): a flat $0.005 per call with no token billing. A CostTracker
    enforces a hard budget; once reached, calls are skipped and an empty list
    is returned so the research loop never crashes.
    """

    def __init__(
        self,
        api_key: str,
        workspace: str | Path = ".",
        context_size: str = "low",
        budget_usd: float = 5.0,
        timeout: float = 20.0,
        domain_hint: str = "",
    ) -> None:
        self.api_key = api_key
        self.context_size = context_size if context_size in {"low", "medium", "high"} else "low"
        self.timeout = float(timeout)
        self.domain_hint = domain_hint
        self._limiter = _RateLimited()
        self.cost_tracker = CostTracker(workspace, budget_usd=budget_usd)

    def search(self, query: str, n: int = 5) -> list[SearchResult]:
        decorated = _decorate_query(query, self.domain_hint)
        if self.cost_tracker.over_budget():
            print(
                f"[search] backend=perplexity budget reached "
                f"(${self.cost_tracker.budget_usd:.2f}); skipping query={decorated!r}"
            )
            return []
        try:
            import requests
        except ImportError:
            print("[search] perplexity backend requires the 'requests' package; returning no results")
            return []

        self._limiter.wait()
        try:
            response = requests.post(
                "https://api.perplexity.ai/search",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "query": decorated,
                    "max_results": n,
                    "search_context_size": self.context_size,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # network / HTTP / JSON errors must not crash the loop
            print(f"[search] perplexity failed for {decorated!r}: {exc}")
            return []

        self.cost_tracker.record_call()
        results: list[SearchResult] = []
        for item in payload.get("results", [])[:n]:
            results.append(
                SearchResult(
                    title=str(item.get("title", "")),
                    url=str(item.get("url", "")),
                    snippet=str(item.get("snippet", "")),
                )
            )
        print(f"[search] backend=perplexity query={decorated!r} hits={len(results)} cost=$0.005")
        return results


def build_search_tool(domain_hint: str = "") -> WebSearchTool:
    """Select the literature backend from WRAF_SEARCH_BACKEND (default perplexity).

    perplexity -> Perplexity Search API (requires WRAF_PERPLEXITY_API_KEY).
    duckduckgo -> SerpAPI when WRAF_SERP_API_KEY is set, else key-free DDG.
    Any misconfiguration degrades gracefully to DuckDuckGo rather than crashing.

    ``domain_hint`` (typically the first line of the task's search_context)
    grounds every query in the task's domain; empty means no decoration.
    """
    backend = env_str("WRAF_SEARCH_BACKEND", "perplexity").strip().lower()
    if backend == "duckduckgo":
        api_key = env_optional("WRAF_SERP_API_KEY")
        if api_key:
            return SerpAPISearch(api_key, domain_hint=domain_hint)
        return DuckDuckGoSearch(domain_hint=domain_hint)

    # Default: Perplexity Search API.
    api_key = env_optional("WRAF_PERPLEXITY_API_KEY")
    if not api_key:
        print(
            "[search] WRAF_SEARCH_BACKEND=perplexity but WRAF_PERPLEXITY_API_KEY is unset; "
            "falling back to DuckDuckGo"
        )
        serp = env_optional("WRAF_SERP_API_KEY")
        return SerpAPISearch(serp, domain_hint=domain_hint) if serp else DuckDuckGoSearch(domain_hint=domain_hint)

    context = env_str("WRAF_SEARCH_CONTEXT_SIZE", "low").strip().lower()
    try:
        budget = float(env_str("WRAF_PERPLEXITY_BUDGET_USD", "5.00"))
    except ValueError:
        budget = 5.0
    workspace = env_str("WRAF_WORKSPACE", "./wraf_workspace")
    return PerplexitySearch(
        api_key,
        workspace=workspace,
        context_size=context,
        budget_usd=budget,
        domain_hint=domain_hint,
    )


def search_literature(query: str, context: str = "", domain_hint: str = "") -> str:
    """Canonical name for the unified search function used by both modes.

    Thin wrapper over call_researcher; ``context`` optionally grounds the query
    in repo specifics without bloating it.
    """
    return call_researcher(query, repo_context=context, domain_hint=domain_hint)


def call_researcher(question: str, repo_context: str = "", domain_hint: str = "") -> str:
    """Tool wrapper: run one literature search and return cited findings.

    Thin adapter over the existing :func:`build_search_tool` backend (Perplexity /
    SerpAPI / DuckDuckGo) for the chat orchestrator. ``repo_context`` optionally
    grounds the query in repo specifics; it is never logged or sent anywhere the
    underlying search backend would not already receive. Returns a plain string.
    """
    query = (question or "").strip()
    if not query:
        return "No question provided."
    if repo_context.strip():
        # Light grounding: bias the query with a short repo hint without bloating it.
        query = f"{query} ({repo_context.strip()[:160]})"
    try:
        results = build_search_tool(domain_hint=domain_hint).search(query, n=5)
    except Exception as exc:  # search must never crash the chat path
        return f"Literature search failed: {exc}"
    if not results:
        return "No literature results found."
    lines = ["Cited findings:"]
    for i, r in enumerate(results, 1):
        snippet = (r.snippet or "").strip()[:240]
        lines.append(f"[{i}] {r.title}\n    {r.url}\n    {snippet}")
    return "\n".join(lines)
