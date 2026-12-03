"""Parse and clean Wikimedia Enterprise HTML dump into data/clean.jsonl."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

from bs4 import BeautifulSoup, Tag

from ingest.explore import find_dump_file, iter_dump_records

DEFAULT_CLEAN_PATH = Path("data/clean.jsonl")

NOISE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "table",
    "figure",
    "[role='navigation']",
    "[aria-hidden='true']",
    ".navbox",
    ".vertical-navbox",
    ".sidebar",
    ".infobox",
    ".metadata",
    ".ambox",
    ".mbox-small",
    ".hatnote",
    ".dablink",
    ".noprint",
    ".mw-editsection",
    ".reference",
    ".reflist",
    ".mw-references-wrap",
    "ol.references",
    "sup.reference",
    ".toc",
    "#toc",
    ".catlinks",
    ".printfooter",
    ".mw-empty-elt",
    ".portal",
    ".sistersitebox",
    ".error",
    ".hiddenStructure",
    "[typeof~='mw:Extension/references']",
    "[typeof~='mw:Transclusion']",
]

SERVICE_SECTION_TITLES = {
    "note",
    "fonti",
    "bibliografia",
    "collegamenti esterni",
    "altri progetti",
    "voci correlate",
}

REDIRECT_PATTERN = re.compile(r"^\s*#(?:REDIRECT|RINVIA)\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def is_redirect_record(record: dict[str, Any], html: str) -> bool:
    """Return True if the record is a redirect page."""
    if record.get("is_redirect") or record.get("redirects"):
        return True
    if html:
        if 'mw:PageProp/redirect' in html:
            return True
        snippet = BeautifulSoup(html[:500], "lxml").get_text(" ", strip=True)
        if REDIRECT_PATTERN.match(snippet):
            return True
    return False


def normalize_date(raw_date: Any) -> str | None:
    """Normalize a date string to ISO-8601 format (YYYY-MM-DD)."""
    if not raw_date or not isinstance(raw_date, str):
        return None
    cleaned = raw_date.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.date().isoformat()
    except ValueError:
        match = re.match(r"^(\d{4}-\d{2}-\d{2})", cleaned)
        if match:
            return match.group(1)
        return None


def normalize_categories(raw_categories: Any) -> list[str]:
    """Normalize categories to a deduplicated list of clean category names."""
    if not raw_categories:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for item in raw_categories:
        if isinstance(item, dict):
            name = item.get("name") or item.get("identifier") or ""
        else:
            name = str(item)
        name = WHITESPACE_RE.sub(" ", name).strip()
        for prefix in ("Categoria:", "Category:"):
            if name.startswith(prefix):
                name = name[len(prefix):].strip()
        if name and name not in seen:
            seen.add(name)
            result.append(name)
    return result


def clean_html(html: str) -> str:
    """Strip navigation, tables, references, templates, and service links from article HTML."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "lxml")

    # Drop service sections wrapped in Parsoid <section> tags
    for section in list(soup.find_all("section")):
        heading = section.find(["h1", "h2", "h3", "h4"])
        if isinstance(heading, Tag):
            heading_text = WHITESPACE_RE.sub(" ", heading.get_text(" ", strip=True)).strip().lower()
            if heading_text in SERVICE_SECTION_TITLES:
                section.decompose()

    # Drop navigation, tables, references, templates, and hidden elements
    for selector in NOISE_SELECTORS:
        for el in soup.select(selector):
            el.decompose()

    # Remove bare external/service links that only say [modifica] or similar
    for a_tag in list(soup.find_all("a")):
        href = a_tag.get("href", "")
        text = a_tag.get_text(strip=True)
        if text in {"[modifica]", "modifica", "[edit]"} or href.startswith("#cite_note"):
            a_tag.decompose()

    # Extract readable text block by block to preserve clean spacing between paragraphs
    root = soup.body if soup.body is not None else soup
    blocks: list[str] = []
    for tag in root.find_all(["p", "h1", "h2", "h3", "h4", "li"]):
        # Skip nested tags whose parent block we already process, or keep leaf paragraphs
        if tag.find_parent(["p", "li"]) is not None:
            continue
        text = WHITESPACE_RE.sub(" ", tag.get_text()).strip()
        if text:
            blocks.append(text)

    if not blocks:
        fallback = WHITESPACE_RE.sub(" ", root.get_text(" ", strip=True)).strip()
        return fallback

    return "\n".join(blocks)


def parse_record(record: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one raw dump record into a cleaned document dict, or None if invalid/skipped."""
    html = (
        record.get("article_body", {}).get("html")
        if isinstance(record.get("article_body"), dict)
        else record.get("html")
    ) or ""

    if is_redirect_record(record, html):
        return None

    body = clean_html(html)
    if not body:
        return None

    title = WHITESPACE_RE.sub(" ", str(record.get("name") or record.get("title") or "")).strip()
    if not title:
        return None

    raw_id = record.get("identifier") if record.get("identifier") is not None else record.get("id")
    doc_id = str(raw_id) if raw_id is not None else title

    raw_date = record.get("date_modified")
    if not raw_date and isinstance(record.get("version"), dict):
        raw_date = record["version"].get("date_modified")
    date = normalize_date(raw_date)

    categories = normalize_categories(record.get("categories"))
    url = str(record.get("url") or "").strip()

    return {
        "id": doc_id,
        "title": title,
        "body": body,
        "date": date,
        "categories": categories,
        "url": url,
    }


def parse_dump(dump_path: Path, output_path: Path = DEFAULT_CLEAN_PATH, limit: int = 0) -> dict[str, int]:
    """Stream-parse the dump into a clean JSONL file, returning processing counters."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()

    stats = {
        "total_read": 0,
        "kept": 0,
        "skipped_redirect_or_empty": 0,
        "skipped_duplicate": 0,
    }

    with output_path.open("w", encoding="utf-8") as out_fh:
        for record in iter_dump_records(dump_path):
            stats["total_read"] += 1
            doc = parse_record(record)
            if doc is None:
                stats["skipped_redirect_or_empty"] += 1
            elif doc["id"] in seen_ids or doc["title"].lower() in seen_titles:
                stats["skipped_duplicate"] += 1
            else:
                seen_ids.add(doc["id"])
                seen_titles.add(doc["title"].lower())
                out_fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
                stats["kept"] += 1

            if limit and stats["total_read"] >= limit:
                break

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean Wikinews HTML dump into JSONL.")
    parser.add_argument("--dump", type=Path, default=None, help="Path to .json.tar.gz dump.")
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEAN_PATH, help="Output JSONL path.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max records to process (0 = all).")
    args = parser.parse_args(argv)

    dump_path = find_dump_file(args.dump)
    stats = parse_dump(dump_path, output_path=args.output, limit=args.limit)
    print(f"Parsed {stats['total_read']} records -> {stats['kept']} kept -> {args.output}")
    print(
        f"  Skipped redirect/empty: {stats['skipped_redirect_or_empty']}, "
        f"duplicates: {stats['skipped_duplicate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
