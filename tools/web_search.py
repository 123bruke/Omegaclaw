"""
Web Search Tool
Stub implementation — extend with DuckDuckGo, SerpAPI, or Tavily for live search.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class WebSearchTool:
    """
    Placeholder web search tool.
    Replace `_search_backend` with a real search provider.
    """

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """
        Perform a web search and return results.

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            List of dicts with 'title', 'url', 'snippet' keys
        """
        logger.info(f"[WebSearch] Query: {query}")
        return self._search_backend(query, max_results)

    def _search_backend(self, query: str, max_results: int) -> list[dict]:
        """
        Replace this method with a real search backend.
        Example integrations:
        - DuckDuckGo: `from duckduckgo_search import DDGS`
        - SerpAPI: `import serpapi`
        - Tavily: `from tavily import TavilyClient`
        """
        logger.warning("[WebSearch] Using stub backend — no real search performed.")
        return [
            {
                "title": f"Result for: {query}",
                "url": "https://example.com",
                "snippet": f"This is a placeholder result for the query: {query}. "
                           "Replace WebSearchTool._search_backend() with a real provider.",
            }
        ]

    def format_results(self, results: list[dict]) -> str:
        """Format search results as a readable string for prompt injection."""
        if not results:
            return "No search results found."
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. [{r['title']}]({r['url']})\n   {r['snippet']}")
        return "\n\n".join(lines)


web_search_tool = WebSearchTool()
