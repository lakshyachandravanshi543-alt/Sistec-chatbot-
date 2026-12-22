import json
import re
import uuid
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

SCRAPED_PATH = Path("data/scraped_pages.json")
QDRANT_PATH = "data/qdrant_db"
COLLECTION_NAME = "sistec_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"

SKIP_PDF_KEYWORDS = [
    "aqar-report-2020-21",
    "aqar-report-2021-22",
    "aqar-report-2022-23",
]
MAX_PDF_CHUNKS = 15


def clean_html_noise(text: str, is_pdf: bool) -> str:
    if is_pdf or not text:
        return text
    # Strip repeated top navbar ending at "ERP Login / Careers"
    parts = re.split(r"ERP\s+Login\s+Careers\s*", text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2 and len(parts[1].strip()) > 100:
        text = parts[1].strip()
    # Strip repeated footer if substantial content remains before it
    footer_parts = re.split(r"(?:Copyright\s*©|All\s+Rights\s+Reserved)", text, maxsplit=1, flags=re.IGNORECASE)
    if len(footer_parts) == 2 and len(footer_parts[0].strip()) > 200:
        text = footer_parts[0].strip()
    return text


def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def ingest_all():
    if not SCRAPED_PATH.exists():
        raise FileNotFoundError(f"Scraped data not found at {SCRAPED_PATH}.")

    pages = json.loads(SCRAPED_PATH.read_text(encoding="utf-8"))
    model = SentenceTransformer(EMBED_MODEL)
    client = QdrantClient(path=QDRANT_PATH)

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    points = []
    seen_urls = set()
    html_count = 0
    pdf_count = 0

    for page in pages:
        url = (page.get("url") or page.get("source_url") or "").strip()
        norm_url = url.rstrip("/").lower()
        if norm_url and norm_url in seen_urls:
            continue
        if norm_url:
            seen_urls.add(norm_url)

        title = (page.get("title") or "SISTec-GN").strip()
        content = page.get("content") or page.get("text") or ""
        is_pdf = url.lower().endswith(".pdf") or page.get("type") == "pdf"

        if is_pdf and any(k in url.lower() for k in SKIP_PDF_KEYWORDS):
            continue

        content = clean_html_noise(content, is_pdf)
        c_size = 1000 if is_pdf else 1500
        raw_chunks = chunk_text(content, chunk_size=c_size, overlap=200)
        if is_pdf:
            raw_chunks = raw_chunks[:MAX_PDF_CHUNKS]

        for chunk in raw_chunks:
            enriched_text = f"Page: {title}\nURL: {url}\nContent: {chunk}"
            vector = model.encode(enriched_text).tolist()
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "text": enriched_text,
                        "title": title,
                        "url": url,
                        "source_type": "pdf" if is_pdf else "html",
                    },
                )
            )
            if is_pdf:
                pdf_count += 1
            else:
                html_count += 1

    for i in range(0, len(points), 100):
        client.upsert(collection_name=COLLECTION_NAME, points=points[i : i + 100])

    print(f"Indexed {len(points)} chunks (HTML: {html_count}, PDF: {pdf_count})")
    client.close()


if __name__ == "__main__":
    ingest_all()