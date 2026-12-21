
import json
from pathlib import Path
from statistics import mean

import torch
from sentence_transformers import CrossEncoder

from retrieve import DocumentationRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALUATION_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "retrieval_queries.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "reranking_results.json"
)

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 10
TOP_K = 5


def load_queries():
    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_reranker():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    try:
        model = CrossEncoder(MODEL_NAME, device=device)
        return model, device
    except Exception as error:
        if device != "mps":
            raise

        print(f"MPS failed: {error}")
        print("Retrying on CPU.")

        return CrossEncoder(MODEL_NAME, device="cpu"), "cpu"


def calculate_metrics(retrieved_ids, relevant_ids):
    top_results = retrieved_ids[:TOP_K]

    hits = set(top_results) & relevant_ids

    precision = len(hits) / TOP_K
    recall = len(hits) / len(relevant_ids)

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(top_results, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


def get_candidates(retriever, query):
    """Union BM25 and semantic candidates without duplicates."""

    candidates = {}

    for results in (
        retriever.bm25_search(query, top_k=CANDIDATE_K),
        retriever.semantic_search(query, top_k=CANDIDATE_K),
    ):
        for result in results:
            chunk = result["chunk"]
            candidates[chunk["chunk_id"]] = chunk

    return list(candidates.values())


def rerank(model, query, candidates):
    if not candidates:
        return []

    pairs = [
        (query, candidate["text"])
        for candidate in candidates
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [
        {
            "chunk": chunk,
            "score": float(score),
        }
        for chunk, score in ranked[:TOP_K]
    ]


def main():
    queries = load_queries()
    retriever = DocumentationRetriever()
    reranker, device = load_reranker()

    print("\nReranking evaluation")
    print("Model:", MODEL_NAME)
    print("Device:", device)
    print("Queries:", len(queries))
    print("Top K:", TOP_K)

    query_results = []

    for query_data in queries:
        query = query_data["question"]
        relevant_ids = set(query_data["relevant_chunk_ids"])

        candidates = get_candidates(retriever, query)
        ranked = rerank(reranker, query, candidates)

        retrieved_ids = [
            item["chunk"]["chunk_id"]
            for item in ranked
        ]

        metrics = calculate_metrics(
            retrieved_ids,
            relevant_ids,
        )

        query_results.append(metrics)

        print("\n" + "-" * 65)
        print("Query:", query_data["query_id"])
        print("Candidate count:", len(candidates))

        for rank, item in enumerate(ranked, start=1):
            chunk = item["chunk"]
            marker = (
                "RELEVANT"
                if chunk["chunk_id"] in relevant_ids
                else ""
            )

            print(
                f"Rank {rank}: {chunk['source']} | "
                f"{chunk['chunk_id']} | "
                f"Score: {item['score']:.4f} | {marker}"
            )

        print(
            f"P@5={metrics['precision']:.3f}, "
            f"R@5={metrics['recall']:.3f}, "
            f"MRR={metrics['mrr']:.3f}"
        )

    summary = {
        metric: mean(result[metric] for result in query_results)
        for metric in ("precision", "recall", "mrr")
    }

    print("\n" + "=" * 65)
    print("CROSS-ENCODER MACRO-AVERAGED RESULTS")
    print("=" * 65)
    print(f"Precision@5: {summary['precision']:.3f}")
    print(f"Recall@5:    {summary['recall']:.3f}")
    print(f"MRR:         {summary['mrr']:.3f}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": MODEL_NAME,
                "device": device,
                "top_k": TOP_K,
                "candidate_k_per_retriever": CANDIDATE_K,
                "query_count": len(queries),
                "labeling_note": "Expanded pilot relevance labels.",
                "results": summary,
            },
            file,
            indent=4,
        )

    print("\nSaved results:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
