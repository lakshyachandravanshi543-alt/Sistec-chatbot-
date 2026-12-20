import hashlib
import json
import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

SCRAPED_PATH = os.path.join("data", "scraped_pages.json")
HASHES_PATH = os.path.join("data", "page_hashes.json")
QDRANT_PATH = os.path.join("data", "qdrant_db")
COLLECTION_NAME = "sistec_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
VECTOR_SIZE = 384
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MAX_PDF_CHUNKS = 30
SKIPPED_ARCHIVE_PDFS = (
    "aqar-report-2020-21",
    "aqar-report-2021-22",
    "aqar-report-2022-23",
)


def should_skip_page(page: dict) -> bool:
    """Return True for old archive PDFs that should not be indexed."""
    lower_url = page["source_url"].lower()
    return any(slug in lower_url for slug in SKIPPED_ARCHIVE_PDFS)


def compute_sha256(text: str) -> str:
    """Return the hex SHA-256 digest of a page's cleaned text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks aligned on whitespace when possible."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_back = min(overlap, chunk_size // 2)

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at != -1:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(end - step_back, start + 1)

    return chunks


def make_point_id(source_url: str, chunk_index: int) -> str:
    """Generate a deterministic UUID string for a chunk."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_url}#chunk={chunk_index}"))


def build_points_for_page(page: dict, embedder: SentenceTransformer) -> list[PointStruct]:
    """Chunk, prepend page context, embed, and build Qdrant PointStruct objects for a page."""
    if should_skip_page(page):
        return []

    url = page["source_url"]
    title = page["title"]
    content_type = page.get("content_type", "html")

    chunks = chunk_text(page["text"])
    if not chunks:
        return []

    if content_type == "pdf" or url.lower().endswith(".pdf"):
        chunks = chunks[:MAX_PDF_CHUNKS]

    contextualized_chunks = [
        f"Page: {title}\nURL: {url}\n{chunk}"
        for chunk in chunks
    ]

    vectors = embedder.encode(contextualized_chunks, show_progress_bar=False)
    points: list[PointStruct] = []
    for idx, (chunk_text_with_ctx, vec) in enumerate(zip(contextualized_chunks, vectors)):
        points.append(
            PointStruct(
                id=make_point_id(url, idx),
                vector=vec.tolist(),
                payload={
                    "source_url": url,
                    "title": title,
                    "content_type": content_type,
                    "chunk_index": idx,
                    "text": chunk_text_with_ctx,
                },
            )
        )
    return points


def ensure_collection(qdrant: QdrantClient, recreate: bool = False) -> None:
    """Create or recreate the Qdrant collection with cosine distance."""
    exists = qdrant.collection_exists(COLLECTION_NAME)
    if recreate and exists:
        qdrant.delete_collection(COLLECTION_NAME)
        exists = False
    if not exists:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def ingest_all(scraped_path: str = SCRAPED_PATH, hashes_path: str = HASHES_PATH) -> None:
    """Load scraped pages, recreate Qdrant index, and save initial SHA-256 hashes."""
    if not os.path.exists(scraped_path):
        raise FileNotFoundError(f"Scraped data not found at {scraped_path}. Run backend/scraper.py first.")

    with open(scraped_path, "r", encoding="utf-8") as f:
        pages: list[dict] = json.load(f)

    embedder = SentenceTransformer(EMBED_MODEL)
    qdrant = QdrantClient(path=QDRANT_PATH)

    try:
        ensure_collection(qdrant, recreate=True)

        all_points: list[PointStruct] = []
        hashes: dict[str, str] = {}

        for page in pages:
            if should_skip_page(page):
                continue
            url = page["source_url"]
            hashes[url] = compute_sha256(page["text"])
            all_points.extend(build_points_for_page(page, embedder))

        batch_size = 128
        for i in range(0, len(all_points), batch_size):
            qdrant.upsert(collection_name=COLLECTION_NAME, points=all_points[i : i + batch_size])

        os.makedirs(os.path.dirname(hashes_path), exist_ok=True)
        with open(hashes_path, "w", encoding="utf-8") as f:
            json.dump(hashes, f, indent=2)

        print(f"Ingested {len(pages)} pages ({len(all_points)} chunks) into {QDRANT_PATH}")
    finally:
        qdrant.close()


if __name__ == "__main__":
    ingest_all()
