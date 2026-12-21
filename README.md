
# DevDocs Intelligence

**An evidence-grounded technical documentation assistant powered by hybrid retrieval and a locally hosted language model.**

DevDocs Intelligence retrieves relevant passages from technical documentation and generates answers with references to the original sources.

It combines lexical search, semantic vector search, Reciprocal Rank Fusion (RRF), cross-encoder reranking experiments, and local LLM inference.

## Features

- **Document ingestion:** Extracts text and metadata from official documentation pages.
- **Configurable chunking:** Character-based chunking with overlap and source metadata.
- **Semantic retrieval:** Sentence Transformers embeddings with FAISS.
- **Keyword retrieval:** BM25 for technical terms and identifiers.
- **Hybrid retrieval:** Reciprocal Rank Fusion combines lexical and semantic rankings.
- **Reranking experiments:** Cross-encoder scoring of retrieved candidates.
- **Local answer generation:** Llama 3.2 3B through Ollama.
- **Source references:** Maps generated citation numbers to retrieved passages and their original URLs.
- **Evidence-based abstention:** Prompts the model to decline questions unsupported by indexed documentation.
- **Web interface:** React and TypeScript frontend connected to a FastAPI backend.

## Architecture

```text
Official Documentation
        |
        v
HTML Ingestion
        |
        v
Text Extraction
        |
        v
Chunking + Metadata
        |
        v
Sentence Transformers
        |
        v
FAISS Vector Index
        |
        +-------------------+
        |                   |
        v                   v
    BM25 Search       Semantic Search
        |                   |
        +---------+---------+
                  |
                  v
             Hybrid RRF
                  |
                  v
          Retrieved Passages
                  |
                  v
          Ollama / Llama 3.2
                  |
                  v
        Answer + Source References
                  |
                  v
          React Dashboard
```

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI, Uvicorn |
| Embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Keyword search | Rank-BM25 |
| Hybrid fusion | Reciprocal Rank Fusion |
| Reranking | CrossEncoder, MS MARCO MiniLM |
| Language model | Llama 3.2 3B |
| Local inference | Ollama |
| Testing | Pytest |

## Documentation Sources

The initial knowledge base contains three curated documentation pages:

1. FastAPI — First Steps
2. PostgreSQL — Creating a Database
3. Docker — Run Your First Container

The current processed dataset contains 32 chunks:

| Source | Chunks |
|---|---:|
| FastAPI | 11 |
| PostgreSQL | 5 |
| Docker | 16 |
| **Total** | **32** |

This is a small initial corpus, not a complete crawl of the documentation websites.

## Local Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Ollama
- Git

### 1. Clone the repository

```bash
git clone https://github.com/itsash04/devdocs-intelligence.git
cd devdocs-intelligence
```

### 2. Create the Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

### 4. Install and start the local language model

Install Ollama from https://ollama.com/download.

Download the model:

```bash
ollama pull llama3.2:3b
```

Make sure the Ollama application is running locally.

### 5. Build the documentation index

From the project root:

```bash
python scripts/ingest.py
python scripts/chunk.py
python scripts/build_vector_index.py
```

These commands regenerate the raw documents, processed chunks, embeddings, and FAISS index.

### 6. Start the backend

In a terminal:

```bash
source .venv/bin/activate

python -m uvicorn app.main:app \
  --app-dir backend \
  --reload \
  --port 8000
```

API documentation:

http://localhost:8000/docs

### 7. Start the frontend

In another terminal:

```bash
cd frontend
npm run dev
```

Open:

http://localhost:5173/

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/query` | POST | Retrieve relevant documentation passages |
| `/answer` | POST | Generate an answer from retrieved evidence |

Example answer request:

```json
{
  "question": "How do I define a GET endpoint in FastAPI?",
  "method": "hybrid",
  "top_k": 5
}
```

Supported retrieval methods:

- `bm25`
- `semantic`
- `hybrid`

## Retrieval Evaluation

A preliminary evaluation compared BM25, FAISS semantic retrieval, and Hybrid RRF using four manually labelled queries.

| Method | Precision@5 | Recall@5 | MRR |
|---|---:|---:|---:|
| BM25 | 0.400 | 0.833 | 1.000 |
| FAISS | 0.300 | 0.667 | 0.646 |
| Hybrid RRF | 0.400 | 0.833 | 1.000 |
| Hybrid + Cross-Encoder | 0.400 | 0.833 | 1.000 |

The cross-encoder experiment reranks a candidate set formed from BM25 and semantic retrieval.

**Experimental limitations:** These are pilot results based on four manually labelled questions and a small documentation corpus. The relevance labels are not exhaustive. The results should not be interpreted as evidence of general retrieval superiority.

Evaluation artifacts are stored in `data/evaluation/`.

## Testing

Run the backend tests with:

```bash
PYTHONPATH=backend python -m pytest backend/tests -v
```

The current test suite includes:

- API endpoint tests
- Request validation tests
- Abstention-detection tests
- Technical tokenization tests
## Application Screenshots

### Dashboard
![Dashboard](docs/dashboard.png)

### Evidence-grounded answer generation
![Answer generation](docs/valid.png)

### Unsupported question handling
![Abstention](docs/invalid.png)
## Current Limitations

- The knowledge base contains only three curated documentation pages.
- Chunking uses a character-based baseline rather than a semantic chunking strategy.
- Retrieval evaluation uses a small, manually labelled query set.
- Citation validation checks that generated citation numbers map to retrieved passages; it does not independently verify factual entailment.
- Abstention detection combines model instructions with phrase-based response detection; it is not a calibrated confidence or evidence-sufficiency model.
- Local inference performance depends on available hardware and memory.

## Future Improvements

- Expand the documentation corpus.
- Add PostgreSQL and pgvector for persistent vector storage.
- Compare additional chunking strategies and embedding models.
- Expand the evaluation dataset.
- Add citation faithfulness and answer-grounding evaluation.
- Investigate additional reranking and retrieval strategies.
- Add Docker-based deployment and CI testing.

## License and Documentation Attribution

Documentation is sourced from the official FastAPI, PostgreSQL, and Docker websites. Their documentation remains subject to the respective projects' licensing and attribution requirements.

The project code can be released under a separate open-source license after reviewing the applicable documentation terms.
