
import json
from pathlib import Path
from statistics import mean

from retrieve import DocumentationRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALUATION_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "retrieval_queries.json"
)

TOP_K = 5


def load_evaluation_queries() -> list[dict]:
    """Load manually labelled evaluation queries."""

    if not EVALUATION_PATH.exists():
        raise FileNotFoundError(EVALUATION_PATH)

    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        queries = json.load(file)

    if not queries:
        raise ValueError("Evaluation dataset is empty.")

    for query in queries:
        if not query.get("relevant_chunk_ids"):
            raise ValueError(
                f"No relevance labels for query: {query.get('query_id')}"
            )

    return queries


def calculate_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = TOP_K,
) -> dict:
    """Calculate Precision@K, Recall@K, and Reciprocal Rank."""

    top_results = retrieved_ids[:k]

    relevant_retrieved = [
        chunk_id
        for chunk_id in top_results
        if chunk_id in relevant_ids
    ]

    precision = len(relevant_retrieved) / k
    recall = len(set(relevant_retrieved)) / len(relevant_ids)

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(top_results, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "relevant_found": len(set(relevant_retrieved)),
    }


def evaluate_method(
    method_name: str,
    retriever: DocumentationRetriever,
    queries: list[dict],
) -> list[dict]:
    """Evaluate one retrieval method across all test queries."""

    method_functions = {
        "BM25": retriever.bm25_search,
        "FAISS": retriever.semantic_search,
        "Hybrid RRF": retriever.hybrid_search,
    }

    search = method_functions[method_name]
    results = []

    for query in queries:
        question = query["question"]

        relevant_ids = set(query["relevant_chunk_ids"])

        retrieved = search(question, top_k=TOP_K)

        retrieved_ids = [
            item["chunk"]["chunk_id"]
            for item in retrieved
        ]

        metrics = calculate_metrics(
            retrieved_ids,
            relevant_ids,
        )

        results.append({
            "query_id": query["query_id"],
            "metrics": metrics,
            "retrieved_ids": retrieved_ids,
        })

    return results


def main():
    queries = load_evaluation_queries()
    retriever = DocumentationRetriever()

    methods = ["BM25", "FAISS", "Hybrid RRF"]
    summary = {}

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION")
    print("=" * 75)
    print(f"Evaluation queries: {len(queries)}")
    print(f"Cutoff: {TOP_K}")

    for method in methods:
        results = evaluate_method(
            method,
            retriever,
            queries,
        )

        summary[method] = {}

        print(f"\n{'-' * 75}")
        print(method)
        print("-" * 75)

        for result in results:
            metrics = result["metrics"]

            print(
                f"{result['query_id']}: "
                f"P@{TOP_K}={metrics['precision']:.3f}, "
                f"R@{TOP_K}={metrics['recall']:.3f}, "
                f"RR={metrics['mrr']:.3f}"
            )

        summary[method] = {
            metric: mean(
                result["metrics"][metric]
                for result in results
            )
            for metric in ("precision", "recall", "mrr")
        }

    print("\n" + "=" * 75)
    print("MACRO-AVERAGED RESULTS")
    print("=" * 75)

    print(
        f"{'Method':<15}"
        f"{'Precision@5':>15}"
        f"{'Recall@5':>15}"
        f"{'MRR':>12}"
    )

    for method, metrics in summary.items():
        print(
            f"{method:<15}"
            f"{metrics['precision']:>15.3f}"
            f"{metrics['recall']:>15.3f}"
            f"{metrics['mrr']:>12.3f}"
        )

    output_path = (
        PROJECT_ROOT / "data" / "evaluation" / "results.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "top_k": TOP_K,
                "query_count": len(queries),
                "labeling_note": (
                    "Pilot evaluation using manually selected "
                    "relevant chunk IDs."
                ),
                "results": summary,
            },
            file,
            indent=4,
        )

    print(f"\nSaved evaluation results to: {output_path}")


if __name__ == "__main__":
    main()
