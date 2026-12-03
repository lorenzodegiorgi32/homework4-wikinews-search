"""Unit tests for HTML parsing, cleaning, and normalization."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile

from ingest.parse import (
    clean_html,
    is_redirect_record,
    normalize_categories,
    normalize_date,
    parse_dump,
    parse_record,
)


def test_clean_html_removes_noise_and_keeps_article_text() -> None:
    html = """
    <html><body>
      <div class="navbox">Menu di navigazione</div>
      <table class="infobox"><tr><td>Tabella dati</td></tr></table>
      <p>Primo paragrafo sulla città di <b>Roma</b> e le elezioni<sup class="reference"><a href="#cite_note-1">[1]</a></sup>.</p>
      <p>Secondo paragrafo con caratteri speciali: à è ì ò ù € «virgolette».</p>
      <section><h2>Note</h2><ol class="references"><li>Fonte esterna</li></ol></section>
      <div class="catlinks">Categoria:Italia</div>
    </body></html>
    """
    cleaned = clean_html(html)
    assert "Primo paragrafo sulla città di Roma e le elezioni." in cleaned
    assert "caratteri speciali: à è ì ò ù € «virgolette»" in cleaned
    assert "Menu di navigazione" not in cleaned
    assert "Tabella dati" not in cleaned
    assert "Fonte esterna" not in cleaned
    assert "Categoria:Italia" not in cleaned


def test_clean_html_empty_inputs() -> None:
    assert clean_html("") == ""
    assert clean_html("   ") == ""
    assert clean_html("<div class='navbox'>Solo rumore</div>") == ""


def test_redirect_detection() -> None:
    assert is_redirect_record({"is_redirect": True}, "<p>abc</p>") is True
    assert is_redirect_record({"redirects": [{"name": "Altro"}]}, "<p>abc</p>") is True
    assert is_redirect_record({}, '<link rel="mw:PageProp/redirect" href="./Altro"/>') is True
    assert is_redirect_record({}, "<p>#RINVIA [[Altro titolo]]</p>") is True
    assert is_redirect_record({}, "<p>Articolo normale di cronaca.</p>") is False


def test_normalize_date() -> None:
    assert normalize_date("2025-03-19T14:22:10Z") == "2025-03-19"
    assert normalize_date("2024-11-05") == "2024-11-05"
    assert normalize_date("") is None
    assert normalize_date(None) is None
    assert normalize_date("non-una-data") is None


def test_normalize_categories() -> None:
    raw = [
        {"name": "Categoria:Italia"},
        {"name": "Politica"},
        "Categoria:Italia",
        "Category:Europa",
        "",
    ]
    assert normalize_categories(raw) == ["Italia", "Politica", "Europa"]
    assert normalize_categories(None) == []


def test_parse_record_and_dump_deduplication(tmp_path: Path) -> None:
    records = [
        {
            "identifier": 1,
            "name": "Notizia Uno",
            "url": "https://it.wikinews.org/wiki/Notizia_Uno",
            "date_modified": "2025-01-10T09:00:00Z",
            "categories": [{"name": "Categoria:Cronaca"}],
            "article_body": {"html": "<p>Testo completo della prima notizia.</p>"},
        },
        {
            "identifier": 1,
            "name": "Notizia Uno",
            "url": "https://it.wikinews.org/wiki/Notizia_Uno",
            "date_modified": "2025-01-10T09:00:00Z",
            "categories": [],
            "article_body": {"html": "<p>Duplicato per ID.</p>"},
        },
        {
            "identifier": 2,
            "name": "Redirect Page",
            "redirects": [{"name": "Notizia Uno"}],
            "article_body": {"html": "<p>#REDIRECT [[Notizia Uno]]</p>"},
        },
        {
            "identifier": 3,
            "name": "Vuota",
            "article_body": {"html": "<table class='infobox'><tr><td>x</td></tr></table>"},
        },
    ]

    ndjson_path = tmp_path / "sample.ndjson"
    ndjson_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    tar_path = tmp_path / "sample.json.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(ndjson_path, arcname="sample.ndjson")

    out_jsonl = tmp_path / "clean.jsonl"
    stats = parse_dump(tar_path, output_path=out_jsonl)

    assert stats["total_read"] == 4
    assert stats["kept"] == 1
    assert stats["skipped_redirect_or_empty"] == 2
    assert stats["skipped_duplicate"] == 1

    saved = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 1
    assert saved[0]["id"] == "1"
    assert saved[0]["date"] == "2025-01-10"
    assert saved[0]["categories"] == ["Cronaca"]

    assert parse_record({"identifier": 9, "name": "No body"}) is None
