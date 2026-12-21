from crewai import Task
from crewai.tasks.conditional_task import ConditionalTask

from src.agents_src.agents.research_agent import research_agent
from src.agents_src.tasks.question_answer_task import AnswerStructure


def needs_web_fallback(output) -> bool:
    try:
        return len(output.pydantic.citations) == 0
    except Exception:
        return True


_WEB_TASK_KWARGS = dict(
    agent=research_agent,
    name="Web Search Fallback Task",
    description="""
    The document knowledge base had no relevant information for the user query "{user_query}".
    Search the public web for this query and synthesize an accurate answer from the results.

    Instructions:
    - Use the web_search_tool to find relevant, credible sources
    - Synthesize a clear, accurate answer grounded strictly in what the search results say
    - Do not fabricate information beyond what the sources support
    - Clearly note in the rationale that this answer came from a web search, not the internal
      document knowledge base
    - Copy the "citations" list from the web_search_tool's output exactly as returned
    """,
    expected_output="""
    A structured JSON object with the following fields:
    {
      "answer": "Direct response to the query, grounded in web search results (1-3 paragraphs).",
      "citations": ["List of citation objects exactly as returned by the tool. Empty list if the search found nothing."],
      "tool_used": "Web Search Tool",
      "rationale": "Brief note that this answer used web search because the internal knowledge base had no relevant information"
    }
    """,
    output_pydantic=AnswerStructure,
)


# Fallback after the RAG task found no citations (used by the "rag" route).
web_search_task = ConditionalTask(condition=needs_web_fallback, **_WEB_TASK_KWARGS)

# Standalone web search (used by the "web" route, chosen by the similarity router).
web_only_task = Task(**_WEB_TASK_KWARGS)
