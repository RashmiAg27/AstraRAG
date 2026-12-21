import logging
import shutil
from pathlib import Path

import chromadb
from bs4 import BeautifulSoup
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.rag_doc_ingestion.config.doc_ingestion_settings import DocIngestionSettings


# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Get a logger for this module
logger = logging.getLogger(__name__)

# Load settings from environment variables
settings = DocIngestionSettings()
# download & load embedding model
logger.info("Loading HuggingFace embedding model...")
embed_model = HuggingFaceEmbedding()


class SimpleHTMLReader(BaseReader):
    """Strips HTML tags down to plain text - SimpleDirectoryReader has no built-in HTML handler."""

    def load_data(self, file, extra_info=None):
        with open(file, encoding="utf-8") as f:
            soup = BeautifulSoup(f, "html.parser")
        text = soup.get_text(separator="\n").strip()
        metadata = {"file_name": Path(file).name}
        if extra_info:
            metadata.update(extra_info)
        return [Document(text=text, metadata=metadata)]


def clear_knowledge_base():
    """Delete every file in DOCUMENTS_DIR and wipe the vector store collection.
    Called on backend startup so each server run begins from a clean slate."""
    docs_dir_path = Path(settings.DOCUMENTS_DIR)
    for f in docs_dir_path.iterdir():
        if f.is_file():
            f.unlink()

    # Wipe the whole vector store directory rather than using Chroma's own
    # delete_collection() - that API only removes the collection's metadata
    # entry, it leaves the old collection generation's on-disk segment
    # folders behind, leaking disk space on every rebuild.
    vector_store_path = Path(settings.VECTOR_STORE_DIR)
    if vector_store_path.exists():
        shutil.rmtree(vector_store_path)
    vector_store_path.mkdir(parents=True, exist_ok=True)
    logger.info("Cleared docs_dir and vector store collection on startup.")


_ingesting = False


def is_ingesting() -> bool:
    return _ingesting


def set_ingesting(value: bool):
    global _ingesting
    _ingesting = value


def build_vector_store_from_documents():
    set_ingesting(True)
    logger.info("Starting vector store ingestion process.")
    try:
        docs_dir_path = settings.DOCUMENTS_DIR
        vector_store_path = settings.VECTOR_STORE_DIR
        collection_name = settings.COLLECTION_NAME
        logger.info(f"Load ing documents from directory: {docs_dir_path}")
        loader = SimpleDirectoryReader(
            input_dir=docs_dir_path,
            file_extractor={".html": SimpleHTMLReader(), ".htm": SimpleHTMLReader()},
        )
        documents = loader.load_data()
        # Create parser with chunking strategy
        parser = SimpleNodeParser.from_defaults(chunk_size=1024, chunk_overlap=50)
        logger.info("Parsing documents into nodes.")
        nodes = parser.get_nodes_from_documents(documents)
        logger.info(f"Parsed {len(nodes)} nodes.")
        # Wipe the whole vector store directory first - rebuilding is a full re-embed, and
        # without this every re-run (e.g. after each upload) would duplicate all prior chunks.
        # Using Chroma's own delete_collection() isn't enough: it only removes the collection's
        # metadata entry and leaves the old segment folders behind on disk.
        vector_store_dir = Path(vector_store_path)
        if vector_store_dir.exists():
            shutil.rmtree(vector_store_dir)
        vector_store_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Initializing ChromaDB persistent client at: {vector_store_path}")
        db = chromadb.PersistentClient(path=vector_store_path)
        # Create or retrieve the vector collection
        chroma_collection = db.get_or_create_collection(name=collection_name)
        logger.info(f"Creating Chroma vector store with collection name: {collection_name}")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        # Create storage context
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        logger.info("Building vector store index.")
        index = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            vector_store=vector_store,
            embed_model=embed_model
        )
        logger.info("Vector store build successfully.")
        return 0
    except Exception as e:
        logger.error(f"Error during vector store build: {e}")
        return 1
    finally:
        set_ingesting(False)


if __name__ == "__main__":
    build_vector_store_from_documents()