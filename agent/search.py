"""
Web Search Functionality

Tavily with stub fallback

"""

import os
import re
from typing import Protocol, runtime_checkable

from .state import SearchResult

MAX_QUERY_CHARS = 400  # Tavily rejects anything longer

@runtime_checkable
class SearchProvider(Protocol):
    # protocol for search providers
    def search(self, query: str, max_results: int = 5) -> list[dict]: ...

class TavilySearch:
    # tavily search provider

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError("TAVILY_API_KEY required")
        
        from tavily import TavilyClient
        self.client = TavilyClient(api_key=self.api_key)

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        # run a tavily search
        # print(f"Query: {query}")
        response = self.client.search(
            query=query[:MAX_QUERY_CHARS],
            max_results=max_results,
            include_raw_content=True,
        )
        # print(f"Response: {response}")
        return response.get("results") or []

class StubSearch:
    """Stub search for testing without API calls."""

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        # return fake results for testing
        return [
            {
                "url": f"https://example.com/result-{i}",
                "title": f"Stub Result {i} for: {query[:30]}",
                "content": f"This is stub content for result {i}. "
                            f"It contains information about {query}. "
                            f"In a real search this would be real content.",
                "raw_content": f"Extended stub content for {query}...",
            }
            for i in range(1, min(max_results + 1, 4))
        ]
    
def get_search_provider(provider: str | SearchProvider = "tavily") -> SearchProvider:
    # pull search provider
    if not isinstance(provider, str):
        return provider
    if provider == "stub":
        return StubSearch()
    elif provider == "tavily":
        return TavilySearch()
    else:
        raise ValueError(f"Unknown search provider: {provider}")
    
def run_search(query: str, provider: SearchProvider, max_results: int = 5) -> SearchResult:
    # Run a single search & return structured result
    results = provider.search(query, max_results=max_results)
    return SearchResult(query=query, results=results or [])

def extract_domain(url: str) -> str:
    # extract domain from URL
    from urllib.parse import urlparse
    try:
        domain = urlparse(url).netloc.rpartition("@")[2]  # some results carry a login part
    except ValueError:
        return ""
    if domain.startswith("www."):
        domain = domain[4:]
    return domain

def page_text(result: dict) -> str:
    """
    the article text of a search result

    raw_content is the whole page, menus and all. Two articles on one site share those
    menus, which would make them look like copies, so only keep lines that read as prose
    """
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", result.get("raw_content") or "")
    lines = [line.strip() for line in text.splitlines()]
    prose = "\n".join(
        line for line in lines
        if len(line.split()) >= 8 or (len(line.split()) >= 4 and line.endswith((".", "!", "?", '"', "”")))
    )
    snippet = result.get("content") or ""
    return prose if len(prose) > len(snippet) else snippet
