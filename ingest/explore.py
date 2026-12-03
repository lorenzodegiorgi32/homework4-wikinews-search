"""Stream-explore the Wikimedia Enterprise HTML tar.gz dump and report corpus statistics."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile
from typing import Any, Iterator

from bs4 import BeautifulSoup

DEFAULT_DUMP_PATH = Path("data/itwikinews-NS0-20250320-ENTERPRISE-HTML.json.tar.gz")
DEFAULT_STATS_PATH = Path("data/explore_stats.json")


def find_dump_file(dump_path: Path | None = None) -> Path:
    """Locate the .json.tar.gz dump file in data/."""
    if dump_path is not None and dump_path.exists():
        return dump_path
    if DEFAULT_DUMP_PATH.exists():
        return DEFAULT_DUMP_PATH
    candidates = sorted(Path("data").glob("*.tar.gz"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"No .tar.gz dump found at {DEFAULT_DUMP_PATH} or in data/. Run `python -m ingest.download` first."
    )


def iter_dump_records(dump_path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON records from a .json.tar.gz NDJSON archive in streaming mode."""
    with tarfile.open(dump_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            for raw_line in fh:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                yield json.loads(line)


def explore_dump(dump_path: Path, sample_limit: int = 0) -> dict[str, Any]:
    """Compute summary statistics on fields, lengths, redirects, dates, and categories."""
    total_records = 0
    top_keys: Counter[str] = Counter()
    redirects = 0
    missing_date = 0
    missing_html = 0
    empty_text = 0
    duplicate_ids = 0
    seen_ids: set[str] = set()
    category_counts: Counter[str] = Counter()
    years: Counter[str] = Counter()
    html_lengths: list[int] = []
    text_lengths: list[int] = []
    sample_records: list[dict[str, Any]] = []

    for record in iter_dump_records(dump_path):
        total_records += 1
        for k in record.keys():
            top_keys[k] += 1

        rec_id = str(record.get("identifier", ""))
        if rec_id:
            if rec_id in seen_ids:
                duplicate_ids += 1
            seen_ids.add(rec_id)

        if record.get("redirects") or record.get("is_redirect"):
            redirects += 1

        date_val = record.get("date_modified") or record.get("version", {}).get("date_modified")
        if not date_val:
            missing_date += 1
        else:
            years[str(date_val)[:4]] += 1

        for cat in record.get("categories") or []:
            if isinstance(cat, dict):
                name = cat.get("name") or cat.get("identifier") or ""
            else:
                name = str(cat)
            if name:
                category_counts[name] += 1

        html = (
            record.get("article_body", {}).get("html")
            if isinstance(record.get("article_body"), dict)
            else record.get("html")
        )
        if not html:
            missing_html += 1
        else:
            html_lengths.append(len(html))
            text = BeautifulSoup(html, "lxml").get_text(" ", strip=True)
            if not text:
                empty_text += 1
            else:
                text_lengths.append(len(text))

        if len(sample_records) < 2:
            sample_records.append(
                {
                    "keys": list(record.keys()),
                    "name": record.get("name"),
                    "identifier": record.get("identifier"),
                    "url": record.get("url"),
                    "date_modified": record.get("date_modified"),
                    "categories_sample": (record.get("categories") or [])[:3],
                }
            )

        if sample_limit and total_records >= sample_limit:
            break

    def _summary(values: list[int]) -> dict[str, float]:
        if not values:
            return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
        ordered = sorted(values)
        n = len(ordered)
        mid = n // 2
        median = float(ordered[mid]) if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0
        return {
            "min": ordered[0],
            "max": ordered[-1],
            "mean": round(sum(ordered) / n, 1),
            "median": median,
        }

    return {
        "dump_path": str(dump_path),
        "total_records": total_records,
        "unique_ids": len(seen_ids),
        "duplicate_ids": duplicate_ids,
        "redirects": redirects,
        "missing_date": missing_date,
        "missing_html": missing_html,
        "empty_text": empty_text,
        "top_keys": dict(top_keys.most_common()),
        "html_length_chars": _summary(html_lengths),
        "plain_text_length_chars": _summary(text_lengths),
        "top_20_categories": dict(category_counts.most_common(20)),
        "articles_by_year": dict(sorted(years.items())),
        "sample_records": sample_records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explore Wikimedia Enterprise HTML dump in streaming mode.")
    parser.add_argument("--dump", type=Path, default=None, help="Path to .json.tar.gz dump.")
    parser.add_argument("--output", type=Path, default=DEFAULT_STATS_PATH, help="Where to save JSON stats.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max records to inspect (0 = all).")
    args = parser.parse_args(argv)

    dump_path = find_dump_file(args.dump)
    stats = explore_dump(dump_path, sample_limit=args.limit)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Explored {stats['total_records']} records from {dump_path}")
    print(f"  Unique IDs: {stats['unique_ids']} | Duplicates: {stats['duplicate_ids']}")
    print(f"  Redirects: {stats['redirects']} | Missing HTML: {stats['missing_html']} | Empty text: {stats['empty_text']}")
    print(f"  Missing date: {stats['missing_date']}")
    print(f"  Plain text length (chars): {stats['plain_text_length_chars']}")
    print(f"  Stats saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
