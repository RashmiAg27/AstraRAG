import logging

from crewai.tools import tool
from ddgs import DDGS

logger = logging.getLogger(__name__)


@tool
def web_search_tool(query: str) -> dict:
    """
    Searches the public web for information. Use this only when the document
    knowledge base (rag_query_tool) has no relevant information for the query.
    Returns web citations (title, snippet, source URL) - it does not generate an
    answer itself, the agent must synthesize one from these results.

    Args:
        query (str): The search query string.

    Returns:
        dict: {'citations': list of dicts with 'file_name' (page title), 'page_label'
              (always None), 'snippet', 'score' (always None), 'url'}
    """
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        logger.error(f"Web search failed: {e}")
        results = []

    citations = [
        {
            "file_name": r.get("title", "Untitled"),
            "page_label": None,
            "snippet": (r.get("body") or "")[:300],
            "score": None,
            "url": r.get("href", ""),
        }
        for r in results
    ]
    return {"citations": citations}
