
import numpy as np
import torch
from sentence_transformers import CrossEncoder

from retrieve import DocumentationRetriever


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 10
TOP_K = 5
BATCH_SIZE = 16

SAMPLE_QUERIES = [
    "How do I create a new PostgreSQL database from the command line?",
    "How do I define a GET endpoint in FastAPI?",
    "How do I run a container using Docker?",
    "How do I create a FastAPI application?",
]


def load_reranker():
    """Load the cross-encoder, falling back to CPU if necessary."""

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Loading cross-encoder on {device}...")

    try:
        return CrossEncoder(MODEL_NAME, device=device), device

    except Exception as error:
        if device != "mps":
            raise

        print(f"MPS loading failed: {error}")
        print("Retrying cross-encoder on CPU...")

        return CrossEncoder(MODEL_NAME, device="cpu"), "cpu"


def retrieve_candidates(retriever, query):
    """Combine BM25 and semantic candidates without duplicates."""

    bm25_results = retriever.bm25_search(
        query,
        top_k=CANDIDATE_K,
    )

    semantic_results = retriever.semantic_search(
        query,
        top_k=CANDIDATE_K,
    )

    candidates = {}

    for result in bm25_results + semantic_results:
        chunk = result["chunk"]
        candidates[chunk["chunk_id"]] = chunk

    return list(candidates.values())


def rerank_results(reranker, query, candidates):
    """Score query-document pairs and rank candidates."""

    if not candidates:
        return []

    pairs = [
        (query, chunk["text"])
        for chunk in candidates
    ]

    scores = reranker.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    scores = np.asarray(scores).reshape(-1)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [
        {
            "chunk": chunk,
            "score": float(score),
            "rank": rank,
        }
        for rank, (chunk, score) in enumerate(ranked[:TOP_K], start=1)
    ]


def main():
    retriever = DocumentationRetriever()
    reranker, device = load_reranker()

    print("\nCross-encoder:", MODEL_NAME)
    print("Device:", device)

    for query in SAMPLE_QUERIES:
        print("\n" + "=" * 70)
        print("QUERY:", query)
        print("=" * 70)

        candidates = retrieve_candidates(retriever, query)

        print(f"Candidate passages: {len(candidates)}")

        results = rerank_results(
            reranker,
            query,
            candidates,
        )

        print("\nRERANKED RESULTS")

        for result in results:
            chunk = result["chunk"]

            print(
                f"\nRank {result['rank']} | "
                f"Score: {result['score']:.4f}"
            )

            print("Source:", chunk["source"])
            print("Title:", chunk["title"])
            print("Chunk ID:", chunk["chunk_id"])
            print("URL:", chunk["url"])
            print("Text:", chunk["text"][:350].replace("\n", " "))

    print("\nReranking experiment completed.")


if __name__ == "__main__":
    main()
