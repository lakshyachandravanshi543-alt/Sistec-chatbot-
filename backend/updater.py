import json
import os

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
from sentence_transformers import SentenceTransformer

from backend.ingest import (
    COLLECTION_NAME,
    EMBED_MODEL,
    HASHES_PATH,
    QDRANT_PATH,
    SCRAPED_PATH,
    build_points_for_page,
    compute_sha256,
    ensure_collection,
)
from backend.scraper import MAX_PAGES, crawl_site, save_pages


def load_hashes(hashes_path: str = HASHES_PATH) -> dict[str, str]:
    """Load existing URL -> SHA-256 hash mapping from disk."""
    if not os.path.exists(hashes_path):
        return {}
    with open(hashes_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_hashes(hashes: dict[str, str], hashes_path: str = HASHES_PATH) -> None:
    """Persist URL -> SHA-256 hash mapping to disk."""
    os.makedirs(os.path.dirname(hashes_path), exist_ok=True)
    with open(hashes_path, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2)


def delete_points_for_url(qdrant: QdrantClient, source_url: str) -> None:
    """Delete all existing Qdrant points matching a given source_url."""
    qdrant.delete(
        collection_name=COLLECTION_NAME,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="source_url", match=MatchValue(value=source_url))]
            )
        ),
    )


def update_live_pages(max_pages: int = MAX_PAGES) -> dict[str, int]:
    """Crawl live pages and re-index only new or modified pages in Qdrant."""
    pages = crawl_site(max_pages=max_pages)
    save_pages(pages, SCRAPED_PATH)

    old_hashes = load_hashes(HASHES_PATH)
    new_hashes = dict(old_hashes)

    changed_pages: list[dict] = []
    unchanged_count = 0
    new_count = 0
    updated_count = 0

    for page in pages:
        url = page["source_url"]
        current_hash = compute_sha256(page["text"])
        previous_hash = old_hashes.get(url)

        if previous_hash is None:
            new_count += 1
            changed_pages.append(page)
            new_hashes[url] = current_hash
        elif previous_hash != current_hash:
            updated_count += 1
            changed_pages.append(page)
            new_hashes[url] = current_hash
        else:
            unchanged_count += 1

    if not changed_pages:
        print(f"No changes detected across {len(pages)} crawled pages.")
        return {"new": 0, "updated": 0, "unchanged": unchanged_count}

    embedder = SentenceTransformer(EMBED_MODEL)
    qdrant = QdrantClient(path=QDRANT_PATH)

    try:
        ensure_collection(qdrant, recreate=False)

        for page in changed_pages:
            url = page["source_url"]
            if url in old_hashes:
                delete_points_for_url(qdrant, url)

            points = build_points_for_page(page, embedder)
            if points:
                qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

        save_hashes(new_hashes, HASHES_PATH)
        print(
            f"Sync complete: {new_count} new, {updated_count} updated, "
            f"{unchanged_count} unchanged."
        )
        return {"new": new_count, "updated": updated_count, "unchanged": unchanged_count}
    finally:
        qdrant.close()


if __name__ == "__main__":
    update_live_pages()
