"""Stream-download the Wikimedia Enterprise HTML dump into data/ without decompressing."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import requests

DEFAULT_DUMP_URL = (
    "https://dumps.wikimedia.org/other/enterprise_html/runs/20250320/"
    "itwikinews-NS0-20250320-ENTERPRISE-HTML.json.tar.gz"
)
DEFAULT_OUTPUT = Path("data/itwikinews-NS0-20250320-ENTERPRISE-HTML.json.tar.gz")


def download_dump(
    url: str = DEFAULT_DUMP_URL,
    output_path: Path = DEFAULT_OUTPUT,
    chunk_size: int = 1024 * 1024,
    force: bool = False,
) -> Path:
    """Download the tar.gz dump in streaming mode to avoid excess memory/disk usage."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Dump already present at {output_path} ({size_mb:.1f} MB). Use --force to re-download.")
        return output_path

    tmp_path = output_path.with_suffix(output_path.suffix + ".part")
    print(f"Downloading {url} -> {output_path}")

    headers = {
        "User-Agent": "WikinewsSearchHomework/1.0 (educational project; python-requests)"
    }
    with requests.get(url, stream=True, timeout=60, headers=headers) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0

        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100 / total
                    print(f"\rDownloaded {downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.1f}%)", end="", flush=True)
                else:
                    print(f"\rDownloaded {downloaded / (1024 * 1024):.1f} MB", end="", flush=True)
        print()

    tmp_path.replace(output_path)
    print(f"Saved dump to {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Wikimedia Enterprise HTML dump for itwikinews.")
    parser.add_argument(
        "--url",
        default=os.environ.get("WIKINEWS_DUMP_URL", DEFAULT_DUMP_URL),
        help="URL of the .json.tar.gz dump.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination path inside data/.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing dump file.")
    args = parser.parse_args(argv)

    try:
        download_dump(url=args.url, output_path=args.output, force=args.force)
    except requests.RequestException as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        print(
            "If the default Wikimedia mirror no longer hosts this run, pass --url <URL_FROM_COURSE> "
            "or place the .json.tar.gz file directly into data/.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
