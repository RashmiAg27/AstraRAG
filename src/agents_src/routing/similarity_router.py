import logging
from typing import Literal

import chromadb
import numpy as np

from src.agents_src.config.agent_settings import AgentSettings
from src.agents_src.tools.rag_qa_tool import embed_model

logger = logging.getLogger(__name__)

Route = Literal["rag", "web"]


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between vector `a` (d,) and each row of `b` (n, d)."""
    denom = np.linalg.norm(b, axis=1) * np.linalg.norm(a)
    denom = np.where(denom == 0, 1e-12, denom)
    return (b @ a) / denom


def _top_cosine_score(text: str, collection, top_k: int) -> float:
    """Highest cosine similarity between `text` and the stored document chunks."""
    query_vec = np.array(embed_model.get_query_embedding(text), dtype=float)
    # Chroma's default index space is L2, so its own distances are not cosine.
    # Fetch the nearest chunks and compute true cosine similarity ourselves.
    res = collection.query(
        query_embeddings=[query_vec.tolist()], n_results=top_k, include=["embeddings"]
    )
    embeddings = res.get("embeddings")
    if embeddings is None or len(embeddings[0]) == 0:
        return 0.0
    return float(_cosine(query_vec, np.array(embeddings[0], dtype=float)).max())


def get_similarity_score(user_query: str, chat_history: list | None = None) -> float:
    """Best cosine similarity of the query against the document knowledge base.

    Follow-ups such as "explain in detail" carry little meaning on their own, so
    the query is also scored together with the previous user message and the
    higher score wins.
    """
    settings = AgentSettings()
    db = chromadb.PersistentClient(path=settings.VECTOR_STORE_DIR)
    collection = db.get_or_create_collection(settings.COLLECTION_NAME)
    if collection.count() == 0:
        return 0.0

    candidates = [user_query]
    previous_user = [m["content"] for m in (chat_history or []) if m.get("role") == "user"]
    if previous_user:
        candidates.append(f"{previous_user[-1]} {user_query}")

    top_k = settings.SIMILARITY_TOP_K
    return max(_top_cosine_score(t, collection, top_k) for t in candidates)


def choose_route(user_query: str, chat_history: list | None = None) -> tuple[Route, float]:
    """Pick which agent handles the query.

    score >= SIMILARITY_THRESHOLD -> "rag" (Question Answer Agent, document store)
    score <  SIMILARITY_THRESHOLD -> "web" (Research Agent, web search)
    """
    threshold = AgentSettings().SIMILARITY_THRESHOLD
    score = get_similarity_score(user_query, chat_history)
    route: Route = "rag" if score >= threshold else "web"
    logger.info(f"Routing: cosine={score:.4f} threshold={threshold} -> {route}")
    return route, score
