from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# load env variables from .env file
load_dotenv()


class AgentSettings(BaseSettings):
    GROQ_API_KEY: str
    DOCUMENTS_DIR: str
    VECTOR_STORE_DIR: str
    COLLECTION_NAME: str
    MODEL_NAME: str
    MODEL_TEMPERATURE: float
    FILES_BASE_URL: str = "http://localhost:8000/files"
    # Cosine similarity (0-1) between the query and its closest document chunk.
    # Tuned for the default bge-small embeddings: on-topic ~0.81+, off-topic ~0.78 or less.
    # At or above the threshold the Question Answer Agent (RAG) handles the query,
    # below it the Research Agent (web search) does.
    SIMILARITY_THRESHOLD: float = 0.80
    SIMILARITY_TOP_K: int = 6

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "allow"
