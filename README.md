# B2B Merchant Customer Support RAG System

An AI-powered Retrieval-Augmented Generation (RAG) system built to handle B2B customer support queries for merchants and developers. The system leverages hybrid retrieval (vector similarity + BM25 keyword search) fused via Reciprocal Rank Fusion (RRF), coupled with response caching for optimal performance and cost-efficiency.

---

## 📖 About the Project

This project aims to automate and streamline customer support for B2B merchants. By loading and indexing support documentation, FAQs, integration guides, and troubleshooting steps, the system provides accurate, natural-language answers to both general merchant queries (e.g., billing, accounts, marketing campaigns) and technical developer inquiries (e.g., OAuth authentication, webhook retries, API rate-limiting).

Key capabilities:
- **Intelligent Response Grounding:** Answers are strictly grounded in the knowledge base, minimizing hallucinations.
- **Support for Slang/Informal Bahasa Indonesia:** The knowledge base keywords and retriever are optimized to understand informal queries (e.g., *"gabisa login gimana"*, *"udah transfer va tapi belum masuk"*).
- **Fast and Cost-Efficient:** Repeated or similar queries are served directly from an in-memory TTL cache, avoiding unnecessary vector database searches and LLM generation costs.

---

## 🛠️ Tech Stack

The system is built on a modern, modular, and lightweight AI stack:

- **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph) (defining the support flow as a state graph with conditional routing).
- **Vector Database:** [ChromaDB](https://www.trychroma.com/) (local, persistent storage for vector embeddings).
- **Keyword Search:** [Rank-BM25](https://github.com/dorianbrown/rank_bm25) (in-memory BM25 index over FAQ entries for precise token matching).
- **LLM & Embeddings:** OpenAI (`gpt-4o-mini` for generation, `text-embedding-3-small` for vector generation).
- **API Framework:** [FastAPI](https://fastapi.tiangolo.com/) (async RESTful API with auto-generated documentation via Swagger).
- **Language:** Python 3.10+

---

## 🔄 System Flow (Architecture)

The workflow is designed as a graph orchestrating state and actions:

```mermaid
graph TD
    User["👤 User Query"] -->|POST /api/v1/query| API["FastAPI Layer"]
    API --> Graph["LangGraph Engine"]
    
    subgraph LangGraph Pipeline
        check_cache["1. Check Response Cache"]
        check_cache -->|Cache Hit| return_cached["✅ Return Response Instantly"]
        check_cache -->|Cache Miss| retrieve["2. Hybrid Retrieval"]
        retrieve --> generate["3. LLM Generation (GPT-4o-mini)"]
        generate --> update_cache["💾 Save to Cache"]
    end
    
    retrieve --> ChromaDB["📚 Vector Search (Cosine Similarity)"]
    retrieve --> BM25["🔍 Keyword Index Search"]
    ChromaDB & BM25 --> RRF["🔀 Reciprocal Rank Fusion"]
    RRF -->|Top-K Context| generate
    
    return_cached --> API
    update_cache --> API
```

### Flow Breakdown:
1. **Cache Lookup:** When a query is received, it is normalized (lowercased, stripped of excess whitespace) and matched against the `ResponseCache`. If a valid entry is found (within TTL), it returns instantly.
2. **Hybrid Search:** If not cached, the `HybridRetriever` runs parallel searches:
   - **Vector Similarity Search** captures semantic intent.
   - **BM25 Search** captures exact matches (e.g. specific IDs like `ACC-001` or error codes like `429`).
   - The results are merged using **Reciprocal Rank Fusion (RRF)** to score and rank documents cleanly.
3. **Grounded Generation:** The top-k documents are injected as context into the prompt. `gpt-4o-mini` processes the prompt under system instructions to generate a response only based on the context.
4. **Cache & Respond:** The response is cached and sent back with references to the source documents.

---

## 📁 Directory Structure

```
B2B Customer Support/
├── merchant_support_knowledge_base/     # Support JSON documents (FAQs)
├── scripts/
│   ├── index_knowledge_base.py          # Command to index documents into ChromaDB
│   └── test_api.py                      # Integration testing script
├── src/
│   ├── agent/                           # LangGraph orchestration logic
│   │   ├── graph.py                     # Graph builder
│   │   ├── nodes.py                     # Nodes (retrieve, generate, check_cache)
│   │   ├── prompts.py                   # System prompts
│   │   └── state.py                     # TypedDict state structure
│   ├── api/                             # FastAPI app and routers
│   │   ├── main.py                      # App entrypoint
│   │   ├── routes.py                    # Query & health endpoints
│   │   └── schemas.py                   # Pydantic schemas
│   ├── cache/                           # Response caching layer
│   ├── indexer/                         # Parsing JSON and embedding pipeline
│   ├── retriever/                       # BM25 and Hybrid retriever classes
│   └── config.py                        # Configuration and settings loader
├── chroma_db/                           # Persisted local ChromaDB data
├── requirements.txt                     # Dependencies list
└── .env                                 # Local configurations & credentials
```

---

## 🚀 How to Run

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Setup Project Environment
Clone or navigate to the workspace directory and set up a virtual environment:
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Windows (CMD):
.\venv\Scripts\activate.bat
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Copy the `.env.example` file to `.env` and fill in your OpenAI API Key:
```bash
cp .env.example .env
```
Open `.env` and configure:
```env
OPENAI_API_KEY=sk-your-real-openai-key-here
```

### 4. Index the Knowledge Base
Run the indexing script to parse JSON files in `merchant_support_knowledge_base`, generate embeddings, and populate your local ChromaDB collection:
```bash
python -m scripts.index_knowledge_base
```

### 5. Start the API Server
Run the FastAPI application with Uvicorn:
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```
Your API server will be live at `http://localhost:8000`.

### 6. Interactive Documentation & Testing
- **Interactive API Docs (Swagger UI):** Open `http://localhost:8000/docs` in your browser.
- **Run Automated Tests:** Run the test suite script to test multiple query types (formal, developer, and slang) as well as the caching system:
  ```bash
  python scripts/test_api.py
  ```

---

## 🔒 API Specifications

### 1. Ask RAG Query
- **Endpoint:** `POST /api/v1/query`
- **Request Body:**
  ```json
  {
    "query": "gabisa login gimana?"
  }
  ```
- **Response:**
  ```json
  {
    "query": "gabisa login gimana?",
    "answer": "Jika Anda tidak bisa login ke dashboard, silakan periksa langkah berikut...\n1. Cek email dan password...\n...",
    "sources": ["TRB-002", "ACC-004"],
    "cached": false
  }
  ```

### 2. Health & Statistics
- **Endpoint:** `GET /api/v1/health`
- **Response:**
  ```json
  {
    "status": "ok",
    "collection_count": 80,
    "cache_size": 4
  }
  ```

### 3. Clear Cache
- **Endpoint:** `POST /api/v1/cache/clear`
- **Response:**
  ```json
  {
    "status": "cache cleared"
  }
  ```
