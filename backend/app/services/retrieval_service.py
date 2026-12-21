
import json
import re
from functools import lru_cache
from pathlib import Path

import faiss
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "vector_metadata.jsonl"
INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "faiss.index"
CONFIG_PATH = PROJECT_ROOT / "data" / "processed" / "vector_config.json"


def tokenize(text: str) -> list[str]:
    """Tokenize technical documentation for BM25."""

    return re.findall(
        r"[a-zA-Z_][a-zA-Z0-9_]*|\d+(?:\.\d+)?",
        text.lower(),
    )


def load_jsonl(path: Path) -> list[dict]:
    """Read JSONL records."""

    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


class DocumentationRetrievalService:
    """Provides BM25, FAISS, and hybrid documentation search."""

    def __init__(self):
        self.chunks = load_jsonl(CHUNKS_PATH)
        self.metadata = load_jsonl(METADATA_PATH)

        chunk_ids = [item["chunk_id"] for item in self.chunks]
        metadata_ids = [item["chunk_id"] for item in self.metadata]

        if chunk_ids != metadata_ids:
            raise ValueError("Chunk and index metadata ordering mismatch.")

        self.index = faiss.read_index(str(INDEX_PATH))

        if self.index.ntotal != len(self.metadata):
            raise ValueError("FAISS index and metadata counts differ.")

        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = json.load(file)

        device = "mps" if torch.backends.mps.is_available() else "cpu"

        self.model = SentenceTransformer(
            config["model_name"],
            device=device,
        )

        tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        print(
            f"Retrieval service loaded: {len(self.chunks)} chunks "
            f"on {device}."
        )

    def bm25_search(self, query: str, top_k: int) -> list[dict]:
        """Retrieve documents using keyword relevance."""

        tokens = tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            if score <= 0:
                continue

            results.append({
                "chunk": self.chunks[index],
                "score": score,
            })

            if len(results) >= top_k:
                break

        return results

    def semantic_search(self, query: str, top_k: int) -> list[dict]:
        """Retrieve documents using normalized vector similarity."""

        vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(
            vector,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue

            results.append({
                "chunk": self.metadata[int(index)],
                "score": float(score),
            })

        return results

    def hybrid_search(self, query: str, top_k: int) -> list[dict]:
        """Fuse BM25 and FAISS rankings using Reciprocal Rank Fusion."""

        candidate_k = min(top_k * 2, len(self.chunks))
        rrf_constant = 60

        keyword_results = self.bm25_search(query, candidate_k)
        semantic_results = self.semantic_search(query, candidate_k)

        fused_scores = {}
        chunk_lookup = {}

        for result_list in (keyword_results, semantic_results):
            for rank, result in enumerate(result_list, start=1):
                chunk = result["chunk"]
                chunk_id = chunk["chunk_id"]

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0.0)
                    + 1.0 / (rrf_constant + rank)
                )

                chunk_lookup[chunk_id] = chunk

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )

        return [
            {
                "chunk": chunk_lookup[chunk_id],
                "score": float(fused_scores[chunk_id]),
            }
            for chunk_id in ranked_ids[:top_k]
        ]

    def search(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
    ) -> list[dict]:
        """Run the requested retrieval method."""

        methods = {
            "bm25": self.bm25_search,
            "semantic": self.semantic_search,
            "hybrid": self.hybrid_search,
        }

        if method not in methods:
            raise ValueError(f"Unsupported retrieval method: {method}")

        results = methods[method](query, top_k)

        formatted = []

        for rank, result in enumerate(results, start=1):
            chunk = result["chunk"]

            formatted.append({
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "title": chunk["title"],
                "url": chunk["url"],
                "score": round(result["score"], 5),
                "text": chunk["text"],
            })

        return formatted


@lru_cache(maxsize=1)
def get_retrieval_service() -> DocumentationRetrievalService:
    """Load the service once and reuse it across API requests."""

    return DocumentationRetrievalService()
