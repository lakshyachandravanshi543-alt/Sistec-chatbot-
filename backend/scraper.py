from collections import deque
import io
import json
import os
import re
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup
from pypdf import PdfReader
import requests

BASE_URL = "https://www.sistecgn.ac.in"
ALLOWED_DOMAINS = {"www.sistecgn.ac.in", "sistecgn.ac.in"}
MAX_PAGES = 150
REQUEST_TIMEOUT = 15
MAX_PDF_BYTES = 15 * 1024 * 1024
OUTPUT_PATH = os.path.join("data", "scraped_pages.json")

# Strictly block ERP, login, admin, portal, and private routes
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
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
    ".zip",
    ".rar",
    ".7z",
    ".mp4",
    ".mp3",
    ".avi",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".xml",
    ".json",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def normalize_url(url: str) -> str:
    """Normalize URL by removing fragments and standardizing trailing slashes."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower() or "https"
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def is_allowed_url(url: str) -> bool:
    """Check that URL belongs to sistecgn.ac.in and is not a blocked or asset route."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.netloc.lower() not in ALLOWED_DOMAINS:
        return False

    lower_url = url.lower()
    if any(keyword in lower_url for keyword in BLOCKED_KEYWORDS):
        return False

    lower_path = parsed.path.lower()
    if any(lower_path.endswith(ext) for ext in IGNORED_EXTENSIONS):
        return False

    return True


def clean_text(raw_text: str) -> str:
    """Collapse excessive whitespace and blank lines into clean readable text."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


GENERIC_TITLES = {"sistec-gn", "sistec", "click here", "read more", "view", "download", "here", ""}


def title_from_url(url: str, suffix: str = "") -> str:
    """Derive a human-readable title from a URL path slug."""
    path = urlparse(url).path.strip("/")
    if not path:
        return f"Home{suffix}"
    slug = os.path.splitext(path.split("/")[-1])[0]
    readable = re.sub(r"[-_]+", " ", slug).strip().title()
    return f"{readable}{suffix}" if readable else f"Official Page{suffix}"


def extract_pdf_text(content: bytes, fallback_title: str, url: str) -> tuple[str, str]:
    """Extract title and cleaned text from a PDF byte payload using pypdf."""
    reader = PdfReader(io.BytesIO(content))
    meta_title = ""
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = str(reader.metadata.title).strip()

    pages_text = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        cleaned_page = clean_text(extracted)
        if cleaned_page:
            pages_text.append(cleaned_page)

    if meta_title and meta_title.lower() not in GENERIC_TITLES and len(meta_title) > 2:
        title = meta_title
    elif fallback_title and fallback_title.lower() not in GENERIC_TITLES:
        title = fallback_title
    else:
        title = title_from_url(url)
    return title, "\n\n".join(pages_text)


def extract_html_page(html: str, url: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Extract title, cleaned body text, and discovered links from an HTML page."""
    soup = BeautifulSoup(html, "html.parser")

    raw_title = soup.title.get_text(strip=True) if soup.title else ""
    cleaned_title = re.sub(r"\s+", " ", raw_title).strip()
    if cleaned_title.lower() in GENERIC_TITLES:
        title = title_from_url(url, suffix=" - SISTec-GN")
    else:
        title = cleaned_title

    discovered: list[tuple[str, str]] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        abs_url = normalize_url(urljoin(url, href))
        if is_allowed_url(abs_url):
            link_text = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
            discovered.append((abs_url, link_text))

    for tag in soup(["script", "style", "noscript", "svg", "iframe", "nav"]):
        tag.decompose()

    text = clean_text(soup.get_text(separator="\n"))
    return title, text, discovered


def crawl_site(max_pages: int = MAX_PAGES) -> list[dict]:
    """Crawl public HTML and PDF pages of sistecgn.ac.in up to max_pages."""
    session = requests.Session()
    session.headers.update(HEADERS)

    start_url = normalize_url(BASE_URL)
    queue: deque[tuple[str, str]] = deque([(start_url, "SISTec GN Home")])
    visited: set[str] = set()
    pages: list[dict] = []

    while queue and len(pages) < max_pages:
        url, link_hint = queue.popleft()
        if url in visited or not is_allowed_url(url):
            continue
        visited.add(url)

        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            final_url = normalize_url(resp.url)
            if not is_allowed_url(final_url):
                continue
            if final_url != url and final_url in visited:
                continue
            visited.add(final_url)

            if resp.status_code != 200:
                continue

            content_type = resp.headers.get("Content-Type", "").lower()
            is_pdf = "application/pdf" in content_type or final_url.lower().endswith(".pdf")

            if is_pdf:
                if len(resp.content) > MAX_PDF_BYTES:
                    continue
                fallback_title = link_hint or os.path.basename(urlparse(final_url).path) or "Official PDF"
                title, text = extract_pdf_text(resp.content, fallback_title, final_url)
                if len(text) >= 80:
                    pages.append({
                        "source_url": final_url,
                        "title": title,
                        "content_type": "pdf",
                        "text": text,
                    })
                    print(f"[{len(pages)}/{max_pages}] PDF: {title} ({final_url})")
            elif "text/html" in content_type or not content_type:
                title, text, discovered = extract_html_page(resp.text, final_url)
                for next_url, next_hint in discovered:
                    if next_url not in visited:
                        queue.append((next_url, next_hint))

                if len(text) >= 80:
                    pages.append({
                        "source_url": final_url,
                        "title": title,
                        "content_type": "html",
                        "text": text,
                    })
                    print(f"[{len(pages)}/{max_pages}] HTML: {title} ({final_url})")
        except Exception as exc:
            print(f"Skipping {url}: {exc}")

    return pages


def save_pages(pages: list[dict], output_path: str = OUTPUT_PATH) -> None:
    """Persist scraped pages to JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    scraped = crawl_site()
    save_pages(scraped)
    print(f"Saved {len(scraped)} pages to {OUTPUT_PATH}")
