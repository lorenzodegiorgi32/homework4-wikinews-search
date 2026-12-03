"""Build a pooled candidate file for 45 realistic queries across multiple ES retrieval systems."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from elasticsearch import Elasticsearch

DEFAULT_ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
DEFAULT_POOL_PATH = Path("eval/candidates_pool.jsonl")

QUERIES: list[dict[str, str]] = [
    # Nomi propri (9)
    {"query_id": "q01", "type": "nome_proprio", "query": "Papa Francesco"},
    {"query_id": "q02", "type": "nome_proprio", "query": "Silvio Berlusconi"},
    {"query_id": "q03", "type": "nome_proprio", "query": "Matteo Salvini"},
    {"query_id": "q04", "type": "nome_proprio", "query": "Giorgia Meloni"},
    {"query_id": "q05", "type": "nome_proprio", "query": "Sergio Mattarella"},
    {"query_id": "q06", "type": "nome_proprio", "query": "Mario Draghi"},
    {"query_id": "q07", "type": "nome_proprio", "query": "Valentino Rossi"},
    {"query_id": "q08", "type": "nome_proprio", "query": "Lewis Hamilton"},
    {"query_id": "q09", "type": "nome_proprio", "query": "Beppe Grillo"},
    # Eventi (9)
    {"query_id": "q10", "type": "evento", "query": "terremoto Aquila"},
    {"query_id": "q11", "type": "evento", "query": "ponte Morandi Genova"},
    {"query_id": "q12", "type": "evento", "query": "elezioni europee"},
    {"query_id": "q13", "type": "evento", "query": "referendum costituzionale"},
    {"query_id": "q14", "type": "evento", "query": "pandemia coronavirus Italia"},
    {"query_id": "q15", "type": "evento", "query": "naufragio Costa Concordia"},
    {"query_id": "q16", "type": "evento", "query": "naufragio Lampedusa"},
    {"query_id": "q17", "type": "evento", "query": "olimpiadi Tokyo"},
    {"query_id": "q18", "type": "evento", "query": "mondiali calcio Italia"},
    # Argomenti (9)
    {"query_id": "q19", "type": "argomento", "query": "riforma pensioni"},
    {"query_id": "q20", "type": "argomento", "query": "sicurezza stradale"},
    {"query_id": "q21", "type": "argomento", "query": "energia rinnovabile"},
    {"query_id": "q22", "type": "argomento", "query": "cambiamento climatico"},
    {"query_id": "q23", "type": "argomento", "query": "immigrazione Mediterraneo"},
    {"query_id": "q24", "type": "argomento", "query": "sciopero trasporti"},
    {"query_id": "q25", "type": "argomento", "query": "intelligenza artificiale"},
    {"query_id": "q26", "type": "argomento", "query": "vaccino covid"},
    {"query_id": "q27", "type": "argomento", "query": "crisi economica eurozona"},
    # Frasi esatte (9)
    {"query_id": "q28", "type": "frase", "query": '"stazione spaziale internazionale"'},
    {"query_id": "q29", "type": "frase", "query": '"corte costituzionale"'},
    {"query_id": "q30", "type": "frase", "query": '"presidente della repubblica"'},
    {"query_id": "q31", "type": "frase", "query": '"coppa italia"'},
    {"query_id": "q32", "type": "frase", "query": '"unione europea"'},
    {"query_id": "q33", "type": "frase", "query": '"decreto sicurezza"'},
    {"query_id": "q34", "type": "frase", "query": '"formula uno"'},
    {"query_id": "q35", "type": "frase", "query": '"giro d\'italia"'},
    {"query_id": "q36", "type": "frase", "query": '"consiglio dei ministri"'},
    # Date e periodi (9)
    {"query_id": "q37", "type": "data", "query": "elezioni politiche 2008"},
    {"query_id": "q38", "type": "data", "query": "festival sanremo 2020"},
    {"query_id": "q39", "type": "data", "query": "terremoto centro italia 2016"},
    {"query_id": "q40", "type": "data", "query": "elezioni americane 2020"},
    {"query_id": "q41", "type": "data", "query": "europei calcio 2008"},
    {"query_id": "q42", "type": "data", "query": "guerra ucraina 2022"},
    {"query_id": "q43", "type": "data", "query": "expo milano 2015"},
    {"query_id": "q44", "type": "data", "query": "elezioni politiche 2013"},
    {"query_id": "q45", "type": "data", "query": "olimpiadi Torino 2006"},
]


def pool_candidates(es: Elasticsearch, output_path: Path = DEFAULT_POOL_PATH, top_k: int = 12) -> int:
    """Pool top_k candidates across 4 retrieval configurations for manual/LLM annotation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    systems = [
        ("news", ["title^3", "body"], None),
        ("news_standard", ["title^3", "body"], None),
        ("news", ["body"], None),
        ("news", ["title"], None),
        ("news", ["title^2", "body"], "AUTO"),
    ]

    with output_path.open("w", encoding="utf-8") as fh:
        for q in QUERIES:
            clean_q = q["query"].replace('"', "").strip()
            merged: dict[str, dict[str, Any]] = {}
            for idx, fields, fuzz in systems:
                if not es.indices.exists(index=idx):
                    continue
                mm: dict[str, Any] = {"query": clean_q, "fields": fields}
                if fuzz:
                    mm["fuzziness"] = fuzz
                resp = es.search(index=idx, body={"query": {"multi_match": mm}, "size": top_k})
                for hit in resp.get("hits", {}).get("hits", []):
                    doc_id = str(hit["_id"])
                    if doc_id not in merged:
                        src = hit["_source"]
                        merged[doc_id] = {
                            "id": doc_id,
                            "title": src.get("title", ""),
                            "date": src.get("date"),
                            "categories": src.get("categories", [])[:4],
                            "body_preview": src.get("body", "")[:300],
                        }
            record = {
                "query_id": q["query_id"],
                "type": q["type"],
                "query": q["query"],
                "candidates": list(merged.values()),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return len(QUERIES)


def main() -> int:
    es = Elasticsearch(DEFAULT_ES_URL)
    count = pool_candidates(es)
    print(f"Pooled candidates for {count} queries -> {DEFAULT_POOL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
