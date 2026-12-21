# AstraRAG

**An agentic RAG chatbot that answers from your own documents and uses a cosine-similarity score to decide when to search the web instead.**

Upload PDFs, Word files or web pages, then ask questions in a chat UI. Every answer comes with citations, either a clickable link to the exact document page or a web URL. Before any agent runs, AstraRAG measures how closely your question matches your documents and sends it to the right agent.

![AstraRAG workflow](docs_assets/workflow.png)

## Features

- **Similarity-based agent routing:** the cosine similarity between the query and the closest document chunk is compared with a configurable threshold to choose the agent.
- **Two CrewAI agents:**
  - **Question Answer Agent** answers from your documents using RAG.
  - **Research Agent** answers from a DuckDuckGo web search.
- **Citations on every answer:** file name, page number, snippet, similarity score and a link that opens the PDF at the right page.
- **Multi-format ingestion:** PDF, DOCX, HTML, or a URL, uploaded straight from the UI.
- **Upload security scanner:** checks file type, size and MIME type, rejects PDFs with JavaScript or launch actions, and blocks unsafe URLs (SSRF protection).
- **Follow-up aware:** a message like "explain in detail" is scored together with your previous question, so it stays on the right route.
- **Transparent responses:** each response reports which `route` was taken (`rag` or `web`) and the `similarity_score`.
- **Docker ready:** one container runs ingestion, the API and the UI.

## How it works

1. **Ingestion.** Upload / URL → Upload Scanner → Text Parsing → Chunking → Embeddings → ChromaDB.
2. **Routing.** For each question, the router embeds the query and computes the cosine similarity against the nearest stored chunks. The highest value is the score.
3. **Answering.**

   | Score | Route | Agent | Source |
   |-------|-------|-------|--------|
   | `>= SIMILARITY_THRESHOLD` | `rag` | Question Answer Agent | Your documents (top-6 chunks from ChromaDB) |
   | `< SIMILARITY_THRESHOLD` | `web` | Research Agent | DuckDuckGo web search |

   If the document agent finds no citations, it still falls back to web search.
4. **Response.** The structured answer is shown in the chat with its sources.

### Choosing the threshold

The default is `0.80`, tuned for the default `bge-small` embeddings. In testing, on-topic questions scored about 0.81 to 0.89 and off-topic ones about 0.72 to 0.78. Embedding models differ, so recalibrate if you change the model or the documents. Lower the threshold to favour your documents, and raise it to send more questions to the web.

## Tech stack

| Layer | Technology |
|-------|-----------|
| Agents | [CrewAI](https://github.com/crewAIInc/crewAI) |
| LLM | Groq (`gpt-oss-120b` by default) |
| Retrieval | LlamaIndex + ChromaDB |
| Embeddings | HuggingFace (`sentence-transformers`) |
| Web search | DuckDuckGo (`ddgs`) |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |

## Project structure

```
AstraRAG/
├── docs_dir/                      # Source documents (served at /files)
├── docs_assets/                   # README images
├── src/
│   ├── agents_src/
│   │   ├── agents/                # Question Answer Agent, Research Agent
│   │   ├── tasks/                 # QA task, web search tasks
│   │   ├── tools/                 # rag_query_tool, web_search_tool
│   │   ├── routing/               # Cosine-similarity router
│   │   ├── llm/                   # Per-agent LLM configuration
│   │   ├── config/                # Agent settings (threshold, model, paths)
│   │   └── crew.py                # qa_crew (RAG) and web_crew (web)
│   ├── backend_src/
│   │   ├── api/                   # /chat/answer, /documents/* endpoints
│   │   ├── services/chat.py       # Routes the query, runs the chosen crew
│   │   └── security/              # Upload and URL scanner
│   ├── frontend_src/              # Streamlit chat UI
│   └── rag_doc_ingestion/         # Chunking, embedding, ChromaDB build
├── Dockerfile
├── start.sh                       # Container entrypoint
└── requirements.txt
```

## Getting started

### Prerequisites

- Python 3.11
- A [Groq API key](https://console.groq.com/)

### 1. Install

```bash
git clone https://github.com/RashmiAg27/AstraRAG.git
cd AstraRAG
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
DOCUMENTS_DIR=./docs_dir
VECTOR_STORE_DIR=./doc_vector_store
COLLECTION_NAME=document_collection
MODEL_NAME=groq/openai/gpt-oss-120b
MODEL_TEMPERATURE=0.0
CHAT_ENDPOINT_URL=http://localhost:8000/chat/answer

# Optional routing settings
SIMILARITY_THRESHOLD=0.80
SIMILARITY_TOP_K=6
```

Use paths that exist on your machine. If `VECTOR_STORE_DIR` points to an empty or wrong location, every query will route to web search.

### 3. Run

```bash
# Build the vector store from the files in docs_dir
python -m src.rag_doc_ingestion.ingest_docs

# Start the API (terminal 1)
python -m src.backend_src.main

# Start the UI (terminal 2)
streamlit run src/frontend_src/app.py
```

Open the UI at <http://localhost:8501>. The API runs on <http://localhost:8000>.

> The API clears the document folder and vector store each time it starts, so only documents uploaded in the current session are searchable.

### Run with Docker

```bash
docker build -t astrarag-chatbot:latest .
docker run -p 8000:8000 -p 8501:8501 -e GROQ_API_KEY=your_groq_api_key astrarag-chatbot:latest
```

Add `-d` to run in the background, and `-e SIMILARITY_THRESHOLD=0.75` to change the threshold.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat/answer` | Send `{"chat_history": [{"role": "user", "content": "..."}]}` and get an answer |
| `POST` | `/documents/upload` | Upload a PDF, DOCX or HTML file (scanned, then ingested) |
| `POST` | `/documents/ingest-url` | Ingest a web page: `{"url": "https://..."}` |
| `GET` | `/documents/status` | `{"ingesting": true/false}` |
| `GET` | `/files/{name}` | Download a stored source document |

Example response from `/chat/answer`:

```json
{
  "answer": "Retrieval-Augmented Generation combines ...",
  "citations": [
    {
      "file_name": "7.1.+Understanding+AI+Agents.pdf",
      "page_label": "3",
      "snippet": "...",
      "score": 0.8612,
      "url": "http://localhost:8000/files/7.1.%2BUnderstanding%2BAI%2BAgents.pdf#page=3"
    }
  ],
  "tool_used": "RAG Retriever",
  "rationale": "...",
  "route": "rag",
  "similarity_score": 0.8929
}
```

## Configuration reference

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | required | Groq API key for the LLM |
| `DOCUMENTS_DIR` | required | Where uploaded documents are stored |
| `VECTOR_STORE_DIR` | required | ChromaDB persistence directory |
| `COLLECTION_NAME` | required | ChromaDB collection name |
| `MODEL_NAME` | required | LLM used by the RAG tool |
| `MODEL_TEMPERATURE` | required | LLM temperature |
| `SIMILARITY_THRESHOLD` | `0.80` | Minimum cosine similarity to use the document agent |
| `SIMILARITY_TOP_K` | `6` | Chunks compared when scoring a query |
| `FILES_BASE_URL` | `http://localhost:8000/files` | Base URL for citation links |
| `CHAT_ENDPOINT_URL` | `http://localhost:8000/chat/answer` | Chat endpoint used by the UI |

## Security

Uploads are limited to 20 MB and to `.pdf`, `.docx`, `.html` and `.htm`. The scanner verifies the real MIME type, rejects encrypted PDFs and PDFs with JavaScript or launch actions, and URL ingestion refuses unsafe targets before fetching.
