import logging
from urllib.parse import quote

from crewai.tools import tool
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core import Settings
import chromadb

from src.agents_src.config.agent_settings import AgentSettings

# Get a logger for this module
logger = logging.getLogger(__name__)

# download & load embedding model
logger.info("Loading HuggingFace embedding model...")
embed_model = HuggingFaceEmbedding()


def _build_source_url(base_url: str, file_name: str, page_label: str | None) -> str:
    url = f"{base_url.rstrip('/')}/{quote(file_name)}"
    if page_label:
        # PDF fragment identifier - browsers/PDF viewers jump straight to the page.
        url += f"#page={page_label}"
    return url


@tool
def rag_query_tool(query: str) -> dict:
    """
    Answers a query by retrieving relevant documents and generating a response.
    Returns the generated answer plus per-chunk citations (file name, page number,
    a text snippet, and a clickable link back to the source file).

    Args:
        query (str): The input query string to be processed.

    Returns:
        dict: A dictionary with the following keys:
            - 'answer': The generated answer string.
            - 'citations': List of citation dicts, one per retrieved chunk, each with
              'file_name', 'page_label' (may be None for non-paginated formats),
              'snippet', 'score', and 'url'.

    Notes:
        - Requires properly configured AgentSettings and access to the vector store.
        - The function loads the embedding model and LLM each time it is called.
    """

    settings = AgentSettings()
    vector_store_path = settings.VECTOR_STORE_DIR
    collection_name = settings.COLLECTION_NAME
    # Configure LLM
    Settings.llm = Groq(
        model=settings.MODEL_NAME,
        temperature=settings.MODEL_TEMPERATURE,
        api_key=settings.GROQ_API_KEY,
    )
    # Load Chroma collection
    db = chromadb.PersistentClient(path=vector_store_path)
    chroma_collection = db.get_or_create_collection(collection_name)
    # connect to the vector store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # Load index from Chroma
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model
    )
    # Create the query engine
    query_engine = index.as_query_engine(similarity_top_k=6)
    # Pass the query to the query engine
    response = query_engine.query(query)

    # # DEBUG: Inspect what ChromaDB actually retrieved
    # logger.info("RAG QUERY: %s", query)
    # logger.info("RETRIEVED CHUNKS: %d", len(response.source_nodes))
    #
    # for i, source_node in enumerate(response.source_nodes, start=1):
    #     node = source_node.node
    #     metadata = node.metadata or {}
    #     logger.info(
    #         "CHUNK %d | score=%s | file=%s | page=%s | text=%s",
    #         i,
    #         source_node.score,
    #         metadata.get("file_name"),
    #         metadata.get("page_label"),
    #         node.get_content()[:500].replace("\n", " "),
    #     )
    #
    # logger.info("RAG ANSWER: %s", response.response)

    #

    citations = []
    for source_node in response.source_nodes:
        metadata = source_node.node.metadata
        file_name = metadata.get("file_name", "unknown")
        page_label = metadata.get("page_label")
        snippet = source_node.node.get_content().strip().replace("\n", " ")
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."
        citations.append({
            "file_name": file_name,
            "page_label": page_label,
            "snippet": snippet,
            "score": round(source_node.score, 4) if source_node.score is not None else None,
            "url": _build_source_url(settings.FILES_BASE_URL, file_name, page_label),
        })

    return {"answer": response.response,
            "citations": citations}


# For direct testing, uncomment the code below and comment out @tool.
# When using CrewAI, uncomment @tool and comment out the test code.

# output = rag_query_tool(query="Explain Ecosystem and Evolution.")
# print(output)
# print(output["answer"])
# print(output["source_files"])