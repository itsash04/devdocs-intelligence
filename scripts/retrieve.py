
import argparse
import json
import re
from pathlib import Path

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "vector_metadata.jsonl"
INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "faiss.index"
CONFIG_PATH = PROJECT_ROOT / "data" / "processed" / "vector_config.json"

TOP_K = 5
RRF_K = 60

SAMPLE_QUERIES = [
    "How do I create a new PostgreSQL database from the command line?",
    "How do I define a GET endpoint in FastAPI?",
    "How do I run a container using Docker?",
]


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL records."""

    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25.

    Preserve underscores so identifiers such as get_user
    remain searchable.
    """

    return re.findall(
        r"[a-zA-Z_][a-zA-Z0-9_]*|\d+(?:\.\d+)?",
        text.lower(),
    )


class DocumentationRetriever:
    """BM25, FAISS semantic, and hybrid retrieval."""

    def __init__(self):
        self.chunks = load_jsonl(CHUNKS_PATH)
        self.metadata = load_jsonl(METADATA_PATH)

        if len(self.chunks) != len(self.metadata):
            raise ValueError("Chunk and metadata counts do not match.")

        chunk_ids = [chunk["chunk_id"] for chunk in self.chunks]
        metadata_ids = [item["chunk_id"] for item in self.metadata]

        if chunk_ids != metadata_ids:
            raise ValueError("Chunk and FAISS metadata order does not match.")

        self.index = faiss.read_index(str(INDEX_PATH))

        if self.index.ntotal != len(self.metadata):
            raise ValueError("FAISS vector count does not match metadata.")

        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = json.load(file)

        self.model = SentenceTransformer(
            config["model_name"],
            device="mps" if self._mps_available() else "cpu",
        )

        # Build the BM25 corpus once, rather than for every query.
        tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"Loaded {len(self.chunks)} documentation chunks.")
        print(f"FAISS index contains {self.index.ntotal} vectors.")

    @staticmethod
    def _mps_available() -> bool:
        import torch
        return torch.backends.mps.is_available()

    def bm25_search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Retrieve chunks using keyword relevance."""

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            # Avoid returning unrelated results with zero BM25 scores.
            if score <= 0:
                continue

            results.append({
                "chunk": self.chunks[index],
                "score": score,
                "rank": len(results) + 1,
            })

            if len(results) >= top_k:
                break

        return results

    def semantic_search(
        self,
        query: str,
        top_k: int = TOP_K,
    ) -> list[dict]:
        """Retrieve chunks using cosine similarity through FAISS."""

        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_vector = query_vector.astype("float32")

        scores, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue

            results.append({
                "chunk": self.metadata[int(index)],
                "score": float(score),
                "rank": len(results) + 1,
            })

        return results

    def hybrid_search(
        self,
        query: str,
        top_k: int = TOP_K,
    ) -> list[dict]:
        """Combine BM25 and semantic rankings using RRF."""

        bm25_results = self.bm25_search(
            query,
            top_k=min(2 * top_k, len(self.chunks)),
        )

        semantic_results = self.semantic_search(
            query,
            top_k=min(2 * top_k, len(self.chunks)),
        )

        fused_scores = {}
        chunk_lookup = {}

        for result_list in (bm25_results, semantic_results):
            for result in result_list:
                chunk = result["chunk"]
                chunk_id = chunk["chunk_id"]
                rank = result["rank"]

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0.0)
                    + 1.0 / (RRF_K + rank)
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
                "score": fused_scores[chunk_id],
                "rank": rank,
            }
            for rank, chunk_id in enumerate(ranked_ids[:top_k], start=1)
        ]


def print_results(method: str, results: list[dict]) -> None:
    """Display ranked results with source information."""

    print(f"\n{'=' * 65}")
    print(method.upper())
    print("=" * 65)

    if not results:
        print("No matching results found.")
        return

    for result in results:
        chunk = result["chunk"]

        print(
            f"\nRank {result['rank']} | "
            f"Score: {result['score']:.4f}"
        )

        print(f"Source: {chunk['source']}")
        print(f"Title: {chunk['title']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"URL: {chunk['url']}")
        print(f"Text: {chunk['text'][:350].replace(chr(10), ' ')}...")


def run_query(
    retriever: DocumentationRetriever,
    query: str,
) -> None:
    """Run all three retrieval methods."""

    print("\n" + "#" * 65)
    print(f"QUERY: {query}")
    print("#" * 65)

    print_results(
        "BM25 keyword search",
        retriever.bm25_search(query),
    )

    print_results(
        "FAISS semantic search",
        retriever.semantic_search(query),
    )

    print_results(
        "Hybrid RRF search",
        retriever.hybrid_search(query),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Search the DevDocs Intelligence knowledge base."
    )

    parser.add_argument(
        "query",
        nargs="*",
        help="Question to search for.",
    )

    args = parser.parse_args()

    retriever = DocumentationRetriever()

    if args.query:
        run_query(retriever, " ".join(args.query))
    else:
        for query in SAMPLE_QUERIES:
            run_query(retriever, query)


if __name__ == "__main__":
    main()
