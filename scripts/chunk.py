
import hashlib
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "documents.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

# Baseline chunking configuration.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def find_chunk_boundary(text: str, start: int, hard_end: int) -> int:
    """
    Find a natural boundary near the end of a chunk.

    Prefer line breaks, sentence endings, or whitespace.
    Avoid splitting words whenever possible.
    """

    search_start = start + int((hard_end - start) * 0.55)
    candidates = []

    # Paragraph or line boundary.
    position = text.rfind("\n", search_start, hard_end)
    if position >= 0:
        candidates.append(position + 1)

    # Sentence boundaries.
    for separator in (". ", "? ", "! "):
        position = text.rfind(separator, search_start, hard_end)
        if position >= 0:
            candidates.append(position + 1)

    # General word boundary.
    position = text.rfind(" ", search_start, hard_end)
    if position >= 0:
        candidates.append(position + 1)

    return max(candidates) if candidates else hard_end


def split_text(text: str) -> list[dict]:
    """
    Split document text into overlapping character-based chunks.

    Returns chunk text and its character offsets in the normalized
    document text.
    """

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")

    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")

    # Normalize whitespace without removing paragraph boundaries.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    chunks = []
    start = 0

    while start < len(text):
        hard_end = min(start + CHUNK_SIZE, len(text))

        if hard_end == len(text):
            end = hard_end
        else:
            end = find_chunk_boundary(text, start, hard_end)

        if end <= start:
            end = hard_end

        raw_chunk = text[start:end]
        leading_spaces = len(raw_chunk) - len(raw_chunk.lstrip())
        trailing_spaces = len(raw_chunk) - len(raw_chunk.rstrip())

        chunk_text = raw_chunk.strip()

        if chunk_text:
            chunks.append(
                {
                    "text": chunk_text,
                    "char_start": start + leading_spaces,
                    "char_end": end - trailing_spaces,
                }
            )

        if end >= len(text):
            break

        # Move backwards to create the desired overlap.
        next_start = max(start + 1, end - CHUNK_OVERLAP)

        # Move to a word boundary if the overlap begins mid-word.
        while (
            next_start < end
            and not text[next_start - 1].isspace()
        ):
            next_start += 1

        # Skip whitespace at the beginning of the next chunk.
        while next_start < end and text[next_start].isspace():
            next_start += 1

        start = next_start

    return chunks


def load_documents() -> list[dict]:
    """Load ingested documents from JSONL."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Document file not found: {INPUT_PATH}. "
            "Run scripts/ingest.py first."
        )

    documents = []

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

    return documents


def create_chunks() -> None:
    """Create metadata-rich chunks from all ingested documents."""

    documents = load_documents()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    source_counts = {}

    for document in documents:
        document_id = document["document_id"]
        source = document["source"]

        text = document.get("content", "")

        if not text.strip():
            print(f"Skipping empty document: {document_id}")
            continue

        document_chunks = split_text(text)

        for index, chunk in enumerate(document_chunks):
            chunk_text = chunk["text"]

            # Stable identifier for this document chunk.
            chunk_id = hashlib.sha256(
                f"{document_id}:{index}:{chunk_text}".encode("utf-8")
            ).hexdigest()[:16]

            record = {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "source": source,
                "title": document["title"],
                "url": document["url"],
                "chunk_index": index,
                "chunk_count": len(document_chunks),
                "char_start": chunk["char_start"],
                "char_end": chunk["char_end"],
                "chunk_size": len(chunk_text),
                "text": chunk_text,
            }

            all_chunks.append(record)

        source_counts[source] = len(document_chunks)

        print(
            f"{source}: {len(document_chunks)} chunks "
            f"from {len(text):,} extracted characters"
        )

    if not all_chunks:
        raise RuntimeError("No chunks were generated.")

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 50)
    print("CHUNKING SUMMARY")
    print("=" * 50)
    print(f"Documents processed: {len(documents)}")
    print(f"Total chunks generated: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE} characters")
    print(f"Chunk overlap: {CHUNK_OVERLAP} characters")
    print(f"Unique chunk IDs: {len(set(c['chunk_id'] for c in all_chunks))}")
    print(f"Output: {OUTPUT_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    create_chunks()
