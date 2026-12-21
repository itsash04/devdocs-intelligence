
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "documents.jsonl"

SOURCES = [
    {
        "source": "FastAPI",
        "url": "https://fastapi.tiangolo.com/tutorial/first-steps/",
    },
    {
        "source": "PostgreSQL",
        "url": "https://www.postgresql.org/docs/current/tutorial-createdb.html",
    },
    {
        "source": "Docker",
        "url": "https://docs.docker.com/learn/content/run-your-first-container/",
    },
]

def extract_content(html: str) -> tuple[str, str]:
    """Extract readable documentation while preserving code formatting."""

    soup = BeautifulSoup(html, "html.parser")

    content = (
        soup.select_one("#docContent")
        or soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )

    # Remove decorative heading links.
    for element in content.select(
        ".headerlink, a.headerlink, .md-content__button"
    ):
        element.decompose()

    heading = content.find(["h1", "h2", "h3"]) or soup.find("title")
    title = heading.get_text(" ", strip=True) if heading else "Untitled"
    title = re.sub(r"\s*(?:¶|#)\s*$", "", title)

    # Remove navigation and non-documentation elements.
    for element in content.select(
        "script, style, noscript, svg, nav, footer, aside, form"
    ):
        element.decompose()

    # Preserve preformatted code blocks separately.
    code_blocks = {}

    for index, pre in enumerate(content.find_all("pre")):
        marker = f"__DEVDOCS_CODE_BLOCK_{index}__"

        code = pre.get_text(separator="", strip=False).strip("\n")

    # Remove escaped presentation wrappers from highlighted terminal output.
        if re.search(r"</?(?:font|span|u|b)\b", code, re.IGNORECASE):
            code = re.sub(
                r"</?(?:font|span|u|b)\b[^>]*>",
                "",
                code,
                flags=re.IGNORECASE,
            )
        code_blocks[marker] = code
        pre.replace_with(NavigableString(f"\n{marker}\n"))

    block_tags = {
        "address", "article", "blockquote", "dd", "div", "dl",
        "dt", "figcaption", "figure", "h1", "h2", "h3",
        "h4", "h5", "h6", "li", "main", "ol", "p",
        "section", "table", "tbody", "td", "th", "thead",
        "tr", "ul"
    }

    def render_node(node) -> str:
        """Preserve inline text and separate block-level elements."""

        if isinstance(node, NavigableString):
            return re.sub(r"\s+", " ", str(node))

        if not isinstance(node, Tag):
            return ""

        if node.name == "br":
            return "\n"

        child_text = "".join(
            render_node(child) for child in node.children
        )

        if node.name in block_tags:
            return "\n" + child_text + "\n"

        return child_text

    raw_text = render_node(content)

    # Clean ordinary HTML whitespace.
    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
    ]

    text = "\n".join(lines)

    # Restore original code block formatting.
    for marker, code in code_blocks.items():
        text = text.replace(marker, code)

    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return title, text

def ingest_documents() -> None:
    """Download the curated documentation pages and save them as JSONL."""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    documents = []

    headers = {
        "User-Agent": "DevDocsIntelligence/0.1 (local documentation indexing project)"
    }

    with httpx.Client(
        timeout=30.0,
        follow_redirects=True,
        headers=headers,
    ) as client:

        for item in SOURCES:
            source = item["source"]
            url = item["url"]

            print(f"\nFetching {source}: {url}")

            try:
                response = client.get(url)
                response.raise_for_status()

                content_type = response.headers.get("content-type", "")

                if "text/html" not in content_type.lower():
                    print(f"  Skipped: unexpected content type: {content_type}")
                    continue

                title, content = extract_content(response.text)

                if len(content) < 100:
                    print("  Skipped: extracted content is too short.")
                    continue

                document_id = hashlib.sha256(
                    url.encode("utf-8")
                ).hexdigest()[:16]

                document = {
                    "document_id": document_id,
                    "source": source,
                    "title": title,
                    "url": str(response.url),
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "content": content,
                    "character_count": len(content),
                }

                documents.append(document)

                print(f"  Success: {title}")
                print(f"  Extracted characters: {len(content):,}")

            except httpx.HTTPError as error:
                print(f"  Failed to fetch {source}: {error}")

    if not documents:
        raise SystemExit(
            "\nNo documents were successfully ingested. "
            "Check your internet connection and try again."
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")

    total_characters = sum(
        document["character_count"] for document in documents
    )

    print("\n" + "=" * 50)
    print("DOCUMENT INGESTION SUMMARY")
    print("=" * 50)
    print(f"Documents successfully ingested: {len(documents)}")
    print(f"Total extracted characters: {total_characters:,}")
    print(f"Output file: {OUTPUT_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    ingest_documents()
