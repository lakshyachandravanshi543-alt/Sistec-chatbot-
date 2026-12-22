import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
from urllib.parse import urljoin, urlparse, urlunparse
import uuid
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup, Comment
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)
import requests

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

from backend.ingest import (
    MAX_PDF_CHUNKS,
    SCRAPED_PATH,
    SKIP_PDF_KEYWORDS,
    chunk_text,
    clean_html_noise,
)
from backend.rag import (
    COLLECTION_NAME,
    embedder,
    embedder_lock,
    qdrant,
    qdrant_lock,
    reload_rag_caches,
)

logger = logging.getLogger("sistec.updater")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_URL = "https://www.sistecgn.ac.in"
SITEMAP_URL = f"{BASE_URL}/sitemap.xml"
ALLOWED_HOSTS = {"sistecgn.ac.in", "www.sistecgn.ac.in"}
VECTOR_SIZE = 384

SCRAPED_JSON_PATH = str(SCRAPED_PATH)
HASHES_PATH = os.path.join("data", "page_hashes.json")
STATE_PATH = os.path.join("data", "updater_state.json")
CHANGELOG_PATH = os.path.join("data", "updater_changelog.json")
BACKUPS_DIR = os.path.join("data", "updater_backups")
MAX_BACKUPS = 5
MAX_CHANGELOG_ENTRIES = 50

REQUEST_TIMEOUT = 15
REQUEST_DELAY_SECONDS = 1.3
MAX_RETRY_AFTER_SECONDS = 10.0
DEFAULT_429_BACKOFF_SECONDS = 2.0
MAX_REDIRECTS = 5
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 50
MAX_DISCOVERED_PER_RUN = 30
MAX_URLS_PER_RUN = 80
SCHEDULER_POLL_SECONDS = 900

TIER_INTERVALS_SECONDS = {
    "fast": 6 * 3600,
    "medium": 24 * 3600,
    "slow": 7 * 24 * 3600,
}

BLOCKED_KEYWORDS = (
    "erp",
    "login",
    "signin",
    "sign-in",
    "admin",
    "wp-admin",
    "wp-login",
    "portal",
    "private",
    "dashboard",
    "auth",
    "logout",
    "password",
    "reset",
    "account",
    "webmail",
    "cpanel",
    "phpmyadmin",
)

IGNORED_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".css", ".js", ".zip", ".rar", ".7z", ".mp4", ".mp3",
    ".avi", ".woff", ".woff2", ".ttf", ".eot", ".xml", ".json",
)

GENERIC_TITLES = {"sistec-gn", "sistec", "click here", "read more", "view", "download", "here", ""}

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
HIDDEN_STYLE_RE = re.compile(r"(display\s*:\s*none|visibility\s*:\s*hidden)", re.IGNORECASE)
BOILERPLATE_LINE_RE = re.compile(
    r"^(Admissions\s*-\s*20\d{2}|ERP Login|Copyright\s*[©Ⓒ]|Website last updated on|Designed & Developed by)",
    re.IGNORECASE,
)
ERROR_PAGE_RE = re.compile(
    r"(404\s+not\s+found|page\s+not\s+found|site\s+under\s+maintenance|temporarily\s+unavailable|"
    r"502\s+bad\s+gateway|503\s+service\s+unavailable|verify\s+you\s+are\s+human|cloudflare)",
    re.IGNORECASE,
)

HEADERS = {
    "User-Agent": "SISTec-GN-Official-Chatbot-Updater/1.0 (+https://www.sistecgn.ac.in)",
}

_run_lock = threading.Lock()
_is_running = False


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def compute_sha256(text: str) -> str:
    """Return the hex SHA-256 digest of cleaned text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_point_id(url: str, chunk_index: int) -> str:
    """Generate a deterministic UUID5 string for a URL chunk."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{url}#chunk={chunk_index}"))


def _should_skip_pdf(url: str, is_pdf: bool) -> bool:
    """Return True for archived PDFs listed in ingest.SKIP_PDF_KEYWORDS."""
    lower_url = url.lower()
    return is_pdf and any(k in lower_url for k in SKIP_PDF_KEYWORDS)


def _page_url(page: dict) -> str:
    """Read URL from either url or source_url key for compatibility."""
    return (page.get("url") or page.get("source_url") or "").strip()


def _page_text(page: dict) -> str:
    """Read text content from either content or text key for compatibility."""
    return page.get("content") or page.get("text") or ""


def is_auto_update_enabled() -> bool:
    """Return whether background auto-updating is enabled via AUTO_UPDATE_ENABLED."""
    return os.getenv("AUTO_UPDATE_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")


def is_update_running() -> bool:
    """Return True if an update or rollback job is currently running."""
    return _is_running


def normalize_url(url: str) -> str:
    """Normalize URL by removing fragments and standardizing trailing slashes."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def is_safe_sistec_url(url: str) -> bool:
    """Strict SSRF-safe domain lock allowing only public sistecgn.ac.in HTTP(S) URLs."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False

    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.username or parsed.password:
        return False

    hostname = (parsed.hostname or "").lower()
    if hostname not in ALLOWED_HOSTS:
        return False

    lower_url = url.lower()
    if any(kw in lower_url for kw in BLOCKED_KEYWORDS):
        return False

    lower_path = parsed.path.lower()
    if any(lower_path.endswith(ext) for ext in IGNORED_EXTENSIONS):
        return False

    return True


def classify_tier(url: str) -> str:
    """Assign a crawl frequency tier (fast, medium, slow) based on URL path."""
    path = urlparse(url).path.lower().strip("/")
    if not path or any(k in path for k in ("notice", "announcement", "event", "placement", "news", "bulletin", "career")):
        return "fast"
    if any(k in path for k in ("policy", "polic", "affiliat", "ragging", "disclosure", "iqac", "naac", "aqar", "nirf", "nba", "report", "code-of-conduct", "governance", "committee", "approval", "strategic")):
        return "slow"
    return "medium"


def classify_category(url: str) -> str:
    """Assign a human-readable category label for Qdrant metadata."""
    path = urlparse(url).path.lower()
    if "admission" in path:
        return "admissions"
    if any(k in path for k in ("programme", "course", "engineering", "management", "bba", "mba")):
        return "academics"
    if any(k in path for k in ("notice", "announcement", "bulletin", "event")):
        return "notices"
    if any(k in path for k in ("placement", "career")):
        return "placements"
    if any(k in path for k in ("facilit", "library", "hostel")):
        return "facilities"
    if any(k in path for k in ("faculty", "principal", "management-team", "advisory")):
        return "people"
    return "general"


def _title_from_url(url: str, suffix: str = "") -> str:
    """Derive a readable title from a URL path slug."""
    path = urlparse(url).path.strip("/")
    if not path:
        return f"Home{suffix}"
    slug = os.path.splitext(path.split("/")[-1])[0]
    readable = re.sub(r"[-_]+", " ", slug).strip().title()
    return f"{readable}{suffix}" if readable else f"Official Page{suffix}"


def _clean_text_lines(raw_text: str) -> str:
    """Strip zero-width characters, boilerplate lines, and excess whitespace."""
    cleaned = ZERO_WIDTH_RE.sub("", raw_text)
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or BOILERPLATE_LINE_RE.match(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def clean_html_content(html: str, url: str) -> tuple[str, str, list[str]]:
    """Sanitize HTML, strip hidden/boilerplate elements, and extract internal links."""
    soup = BeautifulSoup(html, "html.parser")

    raw_title = soup.title.get_text(strip=True) if soup.title else ""
    cleaned_title = ZERO_WIDTH_RE.sub("", re.sub(r"\s+", " ", raw_title)).strip()
    if cleaned_title.lower() in GENERIC_TITLES:
        title = _title_from_url(url, suffix=" - SISTec-GN")
    else:
        title = cleaned_title

    discovered: list[str] = []
    seen_links: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        abs_url = normalize_url(urljoin(url, href))
        if abs_url not in seen_links and is_safe_sistec_url(abs_url):
            seen_links.add(abs_url)
            discovered.append(abs_url)

    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    for tag in soup(["script", "style", "noscript", "svg", "iframe", "nav", "footer", "header"]):
        tag.decompose()

    for tag in soup.find_all(True):
        if not getattr(tag, "attrs", None):
            continue
        aria_hidden = str(tag.attrs.get("aria-hidden", "")).lower() == "true"
        has_hidden_attr = "hidden" in tag.attrs
        style_attr = str(tag.attrs.get("style", ""))
        if aria_hidden or has_hidden_attr or HIDDEN_STYLE_RE.search(style_attr):
            tag.decompose()

    text = _clean_text_lines(soup.get_text(separator="\n"))
    text = clean_html_noise(text, is_pdf=False)
    return title, text, discovered


def extract_pdf_content(content: bytes, url: str, fallback_title: str = "") -> tuple[str, str]:
    """Extract cleaned text from a PDF using pypdf with size and page limits."""
    if PdfReader is None:
        logger.warning("pypdf is not installed; skipping PDF extraction for %s", url)
        return _title_from_url(url), ""

    if len(content) > MAX_PDF_BYTES:
        logger.warning("Skipping oversized PDF (>10MB): %s", url)
        return _title_from_url(url), ""

    reader = PdfReader(io.BytesIO(content))
    if len(reader.pages) > MAX_PDF_PAGES:
        logger.info("Capping PDF %s at %d/%d pages", url, MAX_PDF_PAGES, len(reader.pages))

    meta_title = ""
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = ZERO_WIDTH_RE.sub("", str(reader.metadata.title)).strip()

    pages_text: list[str] = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        extracted = page.extract_text() or ""
        cleaned_page = _clean_text_lines(extracted)
        if cleaned_page:
            pages_text.append(cleaned_page)

    if meta_title and meta_title.lower() not in GENERIC_TITLES and len(meta_title) > 2:
        title = meta_title
    elif fallback_title and fallback_title.lower() not in GENERIC_TITLES:
        title = fallback_title
    else:
        title = _title_from_url(url)

    return title, "\n\n".join(pages_text)


def is_error_or_maintenance_page(text: str) -> bool:
    """Detect short error, maintenance, or anti-bot pages that must not overwrite good data."""
    if len(text) < 600 and ERROR_PAGE_RE.search(text):
        return True
    return False


def check_anti_wipe(previous_text: str | None, new_text: str) -> bool:
    """Return True if new_text passes anti-wipe shrink check; False if shrink > 50%."""
    if not previous_text or len(previous_text) <= 300:
        return True
    return len(new_text) >= 0.5 * len(previous_text)


def _parse_retry_after(header_value: str | None) -> float:
    """Parse numeric Retry-After seconds safely and cap at MAX_RETRY_AFTER_SECONDS."""
    if not header_value:
        return DEFAULT_429_BACKOFF_SECONDS
    try:
        delay = float(header_value.strip())
    except ValueError:
        return DEFAULT_429_BACKOFF_SECONDS
    if delay <= 0:
        return DEFAULT_429_BACKOFF_SECONDS
    return min(delay, MAX_RETRY_AFTER_SECONDS)


def fetch_with_safe_redirects(
    session: requests.Session,
    url: str,
    cond_headers: dict[str, str] | None = None,
) -> requests.Response:
    """Fetch a URL while validating every redirect hop and retrying once on HTTP 429."""
    current_url = url
    req_headers = dict(HEADERS)
    if cond_headers:
        req_headers.update(cond_headers)
    retried_429 = False

    for _ in range(MAX_REDIRECTS + 2):
        if not is_safe_sistec_url(current_url):
            raise ValueError(f"Blocked unsafe URL: {current_url}")

        resp = session.get(
            current_url,
            headers=req_headers,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
        )
        if resp.status_code == 429 and not retried_429:
            retried_429 = True
            backoff = _parse_retry_after(resp.headers.get("Retry-After"))
            logger.info("HTTP 429 for %s; retrying once after %.1fs", current_url, backoff)
            time.sleep(backoff)
            continue
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location", "").strip()
            if not location:
                return resp
            next_url = normalize_url(urljoin(current_url, location))
            if not is_safe_sistec_url(next_url):
                raise ValueError(f"Blocked unsafe redirect target: {next_url}")
            current_url = next_url
            req_headers.pop("If-None-Match", None)
            req_headers.pop("If-Modified-Since", None)
            continue
        return resp

    raise ValueError(f"Too many redirects for {url}")


def _atomic_write_json(path: str, data: object) -> None:
    """Atomically write JSON to disk using a temporary file and os.replace."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _load_json(path: str, default: object) -> object:
    """Load JSON from disk if present, otherwise return default."""
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_qdrant_collection() -> None:
    """Ensure the shared Qdrant collection exists under qdrant_lock."""
    with qdrant_lock:
        if not qdrant.collection_exists(COLLECTION_NAME):
            qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )


def _delete_url_points(url: str) -> None:
    """Delete all Qdrant points matching url/source_url under qdrant_lock."""
    with qdrant_lock:
        qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=FilterSelector(
                filter=Filter(
                    should=[
                        FieldCondition(key="url", match=MatchValue(value=url)),
                        FieldCondition(key="source_url", match=MatchValue(value=url)),
                    ]
                )
            ),
        )


def _build_updater_points(page: dict, tier: str, category: str, now_iso: str) -> list[PointStruct]:
    """Chunk, match ingest.py payload schema, embed under embedder_lock, and build Qdrant points."""
    url = _page_url(page)
    title = (page.get("title") or "SISTec-GN").strip()
    raw_text = _page_text(page)
    is_pdf = url.lower().endswith(".pdf") or page.get("type") == "pdf" or page.get("content_type") == "pdf"

    if not url or _should_skip_pdf(url, is_pdf):
        return []

    cleaned = clean_html_noise(raw_text, is_pdf)
    c_size = 1000 if is_pdf else 1500
    chunks = chunk_text(cleaned, chunk_size=c_size, overlap=200)
    if is_pdf:
        chunks = chunks[:MAX_PDF_CHUNKS]
    if not chunks:
        return []

    enriched = [f"Page: {title}\nURL: {url}\nContent: {chunk}" for chunk in chunks]
    with embedder_lock:
        vectors = embedder.encode(enriched, show_progress_bar=False)

    content_hash = compute_sha256(cleaned)
    points: list[PointStruct] = []
    for idx, (enriched_text, vec) in enumerate(zip(enriched, vectors)):
        points.append(
            PointStruct(
                id=make_point_id(url, idx),
                vector=vec.tolist(),
                payload={
                    "text": enriched_text,
                    "title": title,
                    "url": url,
                    "source_url": url,
                    "source_type": "pdf" if is_pdf else "html",
                    "content_hash": content_hash,
                    "last_verified": now_iso,
                    "ingested_at": now_iso,
                    "tier": tier,
                    "category": category,
                },
            )
        )
    return points


def _save_backup_snapshot(affected_urls: list[str], old_pages_map: dict[str, dict]) -> str | None:
    """Save a compact backup snapshot of affected URLs before modifying data."""
    if not affected_urls:
        return None
    os.makedirs(BACKUPS_DIR, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot_path = os.path.join(BACKUPS_DIR, f"backup_{ts}.json")
    snapshot = {
        "created_at": utc_now_iso(),
        "affected_urls": {url: old_pages_map.get(url) for url in affected_urls},
    }
    _atomic_write_json(snapshot_path, snapshot)

    backups = sorted(
        f for f in os.listdir(BACKUPS_DIR)
        if f.startswith("backup_") and f.endswith(".json")
    )
    for stale in backups[:-MAX_BACKUPS]:
        os.remove(os.path.join(BACKUPS_DIR, stale))

    return snapshot_path


def _append_changelog(entry: dict) -> None:
    """Append a run summary entry to data/updater_changelog.json."""
    entries: list[dict] = _load_json(CHANGELOG_PATH, [])
    entries.append(entry)
    _atomic_write_json(CHANGELOG_PATH, entries[-MAX_CHANGELOG_ENTRIES:])


def _discover_sitemap_urls(session: requests.Session) -> list[str]:
    """Fetch and parse sitemap.xml URLs filtered by the strict domain lock."""
    urls: list[str] = []
    try:
        resp = session.get(SITEMAP_URL, headers=HEADERS, timeout=REQUEST_TIMEOUT, allow_redirects=False)
        if resp.status_code != 200:
            return urls
        root = ET.fromstring(resp.text)
        for loc in root.iter():
            if loc.tag.endswith("loc") and loc.text:
                candidate = normalize_url(loc.text)
                if is_safe_sistec_url(candidate):
                    urls.append(candidate)
    except Exception as exc:
        logger.debug("Sitemap check skipped: %s", exc)
    return urls


def _is_tier_due(tier: str, url_state: dict, now_ts: float) -> bool:
    """Return True if a URL's tier interval has elapsed since last_checked_ts."""
    last_ts = float(url_state.get("last_checked_ts", 0.0))
    interval = TIER_INTERVALS_SECONDS.get(tier, TIER_INTERVALS_SECONDS["medium"])
    return (now_ts - last_ts) >= interval


def run_update(
    tier: str = "all",
    target_url: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Execute a full or tiered live website sync against Qdrant and scraped_pages.json."""
    global _is_running
    if not _run_lock.acquire(blocking=False):
        return {"status": "conflict", "message": "An update job is already running."}

    _is_running = True
    started_at = utc_now_iso()
    start_perf = time.perf_counter()

    summary = {
        "timestamp": started_at,
        "tier": tier,
        "dry_run": dry_run,
        "added": [],
        "updated": [],
        "unchanged": 0,
        "skipped": [],
        "deleted": [],
        "errors": [],
        "duration_s": 0.0,
    }

    try:
        if target_url:
            norm_target = normalize_url(target_url)
            if not is_safe_sistec_url(norm_target):
                raise ValueError(f"URL rejected by domain lock: {target_url}")

        pages_list: list[dict] = _load_json(SCRAPED_JSON_PATH, [])
        pages_map: dict[str, dict] = {}
        for p in pages_list:
            u = _page_url(p)
            if u:
                pages_map[normalize_url(u)] = p

        hashes_map: dict[str, str] = _load_json(HASHES_PATH, {})
        state: dict = _load_json(STATE_PATH, {"urls": {}, "last_run": None})
        url_states: dict[str, dict] = state.setdefault("urls", {})

        session = requests.Session()
        now_ts = time.time()
        now_iso = utc_now_iso()

        if target_url:
            candidate_urls = [normalize_url(target_url)]
        else:
            seeded = list(pages_map.keys())
            for seed in (
                normalize_url(BASE_URL),
                normalize_url(f"{BASE_URL}/admissions"),
                normalize_url(f"{BASE_URL}/newsletters-bulletins"),
            ):
                if seed not in seeded:
                    seeded.append(seed)
            for sm_url in _discover_sitemap_urls(session):
                if sm_url not in seeded:
                    seeded.append(sm_url)

            candidate_urls = []
            for u in seeded:
                if not is_safe_sistec_url(u):
                    continue
                u_tier = classify_tier(u)
                if (
                    tier == "all"
                    or (tier == "due" and _is_tier_due(u_tier, url_states.get(u, {}), now_ts))
                    or u_tier == tier
                ):
                    candidate_urls.append(u)
                if len(candidate_urls) >= MAX_URLS_PER_RUN:
                    break

        discovered_extra: list[str] = []
        changed_pages: list[tuple[dict, str, str]] = []
        urls_to_delete: list[str] = []

        for idx, url in enumerate(candidate_urls):
            if idx > 0:
                time.sleep(REQUEST_DELAY_SECONDS)

            u_state = url_states.setdefault(url, {})
            u_tier = classify_tier(url)
            u_cat = classify_category(url)
            cond_headers: dict[str, str] = {}
            if u_state.get("etag"):
                cond_headers["If-None-Match"] = u_state["etag"]
            if u_state.get("last_modified"):
                cond_headers["If-Modified-Since"] = u_state["last_modified"]

            try:
                resp = fetch_with_safe_redirects(session, url, cond_headers=cond_headers)
                u_state["last_checked_ts"] = time.time()
                u_state["last_checked"] = now_iso

                if resp.status_code == 304:
                    u_state["consecutive_404"] = 0
                    summary["unchanged"] += 1
                    continue

                if resp.status_code in (404, 410):
                    misses = int(u_state.get("consecutive_404", 0)) + 1
                    u_state["consecutive_404"] = misses
                    if misses >= 3 and url in pages_map:
                        urls_to_delete.append(url)
                    else:
                        summary["skipped"].append({"url": url, "reason": f"http_{resp.status_code}_count_{misses}"})
                    continue

                if resp.status_code != 200:
                    summary["skipped"].append({"url": url, "reason": f"http_{resp.status_code}"})
                    continue

                u_state["consecutive_404"] = 0
                if resp.headers.get("ETag"):
                    u_state["etag"] = resp.headers["ETag"]
                if resp.headers.get("Last-Modified"):
                    u_state["last_modified"] = resp.headers["Last-Modified"]

                ctype = resp.headers.get("Content-Type", "").lower()
                is_pdf = "application/pdf" in ctype or url.lower().endswith(".pdf")

                if _should_skip_pdf(url, is_pdf):
                    summary["skipped"].append({"url": url, "reason": "archive_pdf_skipped"})
                    continue

                if is_pdf:
                    title, text = extract_pdf_content(resp.content, url)
                    content_type = "pdf"
                elif "text/html" in ctype or not ctype:
                    title, text, links = clean_html_content(resp.text, url)
                    content_type = "html"
                    if not target_url and u_tier == "fast" and len(discovered_extra) < MAX_DISCOVERED_PER_RUN:
                        for link in links:
                            if link not in pages_map and link not in candidate_urls and link not in discovered_extra:
                                discovered_extra.append(link)
                                if len(discovered_extra) >= MAX_DISCOVERED_PER_RUN:
                                    break
                else:
                    summary["skipped"].append({"url": url, "reason": f"unsupported_content_type:{ctype}"})
                    continue

                if len(text) < 80 or is_error_or_maintenance_page(text):
                    summary["skipped"].append({"url": url, "reason": "empty_or_error_page"})
                    continue

                prev_page = pages_map.get(url)
                prev_text = _page_text(prev_page) if prev_page else None
                if not check_anti_wipe(prev_text, text):
                    summary["skipped"].append({"url": url, "reason": "anti_wipe_shrink_guard"})
                    continue

                new_hash = compute_sha256(text)
                old_hash = hashes_map.get(url)
                if old_hash == new_hash and prev_page is not None:
                    summary["unchanged"] += 1
                    continue

                page_obj = {
                    "url": url,
                    "source_url": url,
                    "title": title,
                    "content_type": content_type,
                    "type": content_type,
                    "text": text,
                }
                changed_pages.append((page_obj, u_tier, u_cat))
                if prev_page is None:
                    summary["added"].append(url)
                else:
                    summary["updated"].append(url)

            except Exception as exc:
                summary["errors"].append({"url": url, "error": str(exc)})
                logger.warning("Failed processing %s: %s", url, exc)

        summary["deleted"] = list(urls_to_delete)
        affected_urls = [_page_url(p) for p, _, _ in changed_pages] + urls_to_delete

        if not dry_run and affected_urls:
            _save_backup_snapshot(affected_urls, pages_map)
            _ensure_qdrant_collection()

            for page_obj, u_tier, u_cat in changed_pages:
                u = _page_url(page_obj)
                _delete_url_points(u)
                points = _build_updater_points(page_obj, u_tier, u_cat, now_iso)
                if points:
                    with qdrant_lock:
                        qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
                pages_map[u] = page_obj
                hashes_map[u] = compute_sha256(page_obj["text"])

            for u in urls_to_delete:
                _delete_url_points(u)
                pages_map.pop(u, None)
                hashes_map.pop(u, None)
                url_states.pop(u, None)

            _atomic_write_json(SCRAPED_JSON_PATH, list(pages_map.values()))
            _atomic_write_json(HASHES_PATH, hashes_map)
            reload_rag_caches()

        summary["duration_s"] = round(time.perf_counter() - start_perf, 2)

        if not dry_run:
            state["last_run"] = summary
            _atomic_write_json(STATE_PATH, state)
            _append_changelog(summary)

        return summary
    finally:
        _is_running = False
        _run_lock.release()


def rollback_last_update() -> dict:
    """Restore the most recent backup snapshot into scraped_pages.json and Qdrant."""
    global _is_running
    if not _run_lock.acquire(blocking=False):
        return {"status": "conflict", "message": "Cannot rollback while an update is running."}

    _is_running = True
    try:
        if not os.path.exists(BACKUPS_DIR):
            return {"status": "not_found", "message": "No backup snapshots available."}

        backups = sorted(
            f for f in os.listdir(BACKUPS_DIR)
            if f.startswith("backup_") and f.endswith(".json")
        )
        if not backups:
            return {"status": "not_found", "message": "No backup snapshots available."}

        latest_path = os.path.join(BACKUPS_DIR, backups[-1])
        snapshot: dict = _load_json(latest_path, {})
        affected: dict = snapshot.get("affected_urls", {})

        pages_list: list[dict] = _load_json(SCRAPED_JSON_PATH, [])
        pages_map: dict[str, dict] = {}
        for p in pages_list:
            u = _page_url(p)
            if u:
                pages_map[normalize_url(u)] = p

        hashes_map: dict[str, str] = _load_json(HASHES_PATH, {})
        now_iso = utc_now_iso()

        _ensure_qdrant_collection()
        restored_count = 0
        removed_count = 0

        for url, old_page in affected.items():
            _delete_url_points(url)
            if old_page is None:
                pages_map.pop(url, None)
                hashes_map.pop(url, None)
                removed_count += 1
            else:
                points = _build_updater_points(
                    old_page,
                    classify_tier(url),
                    classify_category(url),
                    now_iso,
                )
                if points:
                    with qdrant_lock:
                        qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
                pages_map[url] = old_page
                hashes_map[url] = compute_sha256(_page_text(old_page))
                restored_count += 1

        _atomic_write_json(SCRAPED_JSON_PATH, list(pages_map.values()))
        _atomic_write_json(HASHES_PATH, hashes_map)
        reload_rag_caches()

        return {
            "status": "ok",
            "snapshot": backups[-1],
            "restored": restored_count,
            "removed": removed_count,
        }
    finally:
        _is_running = False
        _run_lock.release()


def get_update_status() -> dict:
    """Return current updater status, schedules, tracked counts, and last 5 changelog entries."""
    state: dict = _load_json(STATE_PATH, {"urls": {}, "last_run": None})
    changelog: list[dict] = _load_json(CHANGELOG_PATH, [])
    return {
        "running": is_update_running(),
        "auto_update_enabled": is_auto_update_enabled(),
        "last_run": state.get("last_run"),
        "schedules_seconds": TIER_INTERVALS_SECONDS,
        "tracked_urls_count": len(state.get("urls", {})),
        "recent_changelog": changelog[-5:],
    }


async def scheduler_loop() -> None:
    """In-process asyncio scheduler loop that triggers due tier updates in a worker thread."""
    logger.info("Auto-updater scheduler loop started.")
    try:
        while True:
            await asyncio.sleep(SCHEDULER_POLL_SECONDS)
            if not is_auto_update_enabled():
                continue
            try:
                await asyncio.to_thread(run_update, "due", None, False)
            except Exception as exc:
                logger.exception("Scheduled update error: %s", exc)
    except asyncio.CancelledError:
        logger.info("Auto-updater scheduler loop cancelled.")
        raise


def main() -> None:
    """CLI entry point for manual or dry-run updates."""
    parser = argparse.ArgumentParser(description="SISTec-GN Website Auto-Updater")
    parser.add_argument("--tier", default="all", choices=["all", "due", "fast", "medium", "slow"])
    parser.add_argument("--url", default=None, help="Optional single sistecgn.ac.in URL to update")
    parser.add_argument("--dry-run", action="store_true", help="Check diffs without modifying Qdrant or data/")
    parser.add_argument("--rollback", action="store_true", help="Rollback to the latest backup snapshot")
    args = parser.parse_args()

    try:
        if args.rollback:
            result = rollback_last_update()
        else:
            result = run_update(tier=args.tier, target_url=args.url, dry_run=args.dry_run)
        print(json.dumps(result, indent=2))
    finally:
        with qdrant_lock:
            qdrant.close()


if __name__ == "__main__":
    main()
