
import json
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "faiss.index"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "vector_metadata.jsonl"
CONFIG_PATH = PROJECT_ROOT / "data" / "processed" / "vector_config.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 16


def load_chunks() -> list[dict]:
    """Load processed chunks from JSONL."""

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {CHUNKS_PATH}. "
            "Run scripts/chunk.py first."
        )

    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not chunks:
        raise ValueError("No chunks found.")

    return chunks


def generate_embeddings(
    texts: list[str],
) -> tuple[np.ndarray, str]:
    """Generate normalized embeddings using MPS when available."""

    preferred_device = (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(f"\nLoading embedding model: {MODEL_NAME}")
    print(f"Preferred device: {preferred_device}")

    try:
        model = SentenceTransformer(
            MODEL_NAME,
            device=preferred_device,
        )

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        actual_device = preferred_device

    except Exception as error:
        if preferred_device != "mps":
            raise

        print(f"\nMPS embedding failed: {error}")
        print("Retrying with CPU...")

        model = SentenceTransformer(
            MODEL_NAME,
            device="cpu",
        )

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        actual_device = "cpu"

    embeddings = np.asarray(embeddings, dtype=np.float32)
    embeddings = np.ascontiguousarray(embeddings)

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    return embeddings, actual_device


def build_index() -> None:
    """Generate embeddings and create a FAISS inner-product index."""

    chunks = load_chunks()
    texts = [chunk["text"] for chunk in chunks]

    if any(not text.strip() for text in texts):
        raise ValueError("One or more chunks contain empty text.")

    print(f"Loaded {len(chunks)} chunks.")

    embeddings, device = generate_embeddings(texts)

    dimension = embeddings.shape[1]

    # Embeddings are normalized, so inner product equals cosine similarity.
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Create output directory if it does not exist.
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))

    # Preserve the exact row-to-chunk mapping used by FAISS.
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    config = {
        "model_name": MODEL_NAME,
        "device_used": device,
        "embedding_dimension": dimension,
        "vector_count": len(chunks),
        "index_type": "IndexFlatIP",
        "similarity_metric": "cosine_similarity",
        "normalized_embeddings": True,
    }

    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print("\n" + "=" * 50)
    print("FAISS INDEX BUILD SUMMARY")
    print("=" * 50)
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Device used: {device}")
    print(f"Embedding dimension: {dimension}")
    print(f"Vectors indexed: {index.ntotal}")
    print(f"FAISS index: {INDEX_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print(f"Configuration: {CONFIG_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    build_index()
