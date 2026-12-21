from crewai import Task
from pydantic import BaseModel
from typing import Optional

from src.agents_src.agents.question_answer_agent import qa_agent


class Citation(BaseModel):
    file_name: str
    page_label: Optional[str] = None
    snippet: str
    score: Optional[float] = None
    url: str


class AnswerStructure(BaseModel):
    answer: str
    citations: list[Citation]
    tool_used: str
    rationale: str


qa_task = Task(
    agent=qa_agent,
    name="Question Answering Task",
    description="""
    Answer the user query "{user_query}" using a Retrieval-Augmented Generation (RAG) pipeline.
    chat_history: "{chat_history}"

    Instructions:
    - Retrieve relevant context from the document store
    - Prioritize evidence that directly addresses the query
    - Synthesize a clear, accurate answer grounded in the retrieved sources or chat history
    - If the query cannot be answered from the knowledge source or chat history, do not generate your own response.
      Instead, state clearly that the knowledge source does not contain the required information.
    - Copy the "citations" list from the rag_query_tool's output exactly as returned - do not invent,
      paraphrase, or alter file names, page numbers, snippets, scores, or urls.
    """,
    expected_output="""
    A structured JSON object with the following fields:
    {
      "answer": "Direct response to the query (1–3 paragraphs, clear and accurate).
                 If no answer is found, return: 'The knowledge source does not contain the required information.'",
      "citations": ["List of citation objects exactly as returned by the tool: file_name, page_label, snippet, score, url. Empty list if none."],
      "tool_used": "Name of the retrieval/analysis tool invoked (e.g., RAG Retriever, VectorDB, ChatHistory, etc.)",
      "rationale": "Brief explanation of why this answer was chosen, or why no relevant information was found"
    }
    """,
    output_pydantic=AnswerStructure,
)