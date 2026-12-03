# Wikinews IT Search Engine (Homework 4 - Ingegneria dei Dati)

Motore di ricerca full-text sulle notizie in italiano di `it.wikinews.org`, costruito a partire dal dump Wikimedia Enterprise HTML (`itwikinews-NS0-20250320`).

## Struttura del progetto

```text
.
├── docker-compose.yml       # Elasticsearch 8.17.4 single-node (ES_JAVA_OPTS=-Xms1g -Xmx1g, mem_limit: 2g)
├── requirements.txt         # Dipendenze Python 3.12 fissate
├── ingest/
│   ├── download.py          # Download in streaming del dump (.json.tar.gz) in data/
│   ├── explore.py           # Esplorazione statistica in streaming -> data/explore_stats.json
│   └── parse.py             # Pulizia HTML (BeautifulSoup+lxml), deduplica, ISO date -> data/clean.jsonl
├── index/
│   ├── build_index.py       # Mapping Elasticsearch (italian / standard, BM25) e bulk indexing
│   └── build_embeddings.py  # Pre-calcolo embedding E5-small (L2 norm) -> data/embeddings.npy
├── search/
│   └── hybrid.py            # DenseRetriever (NumPy) + Reciprocal Rank Fusion (RRF)
├── api/
│   └── main.py              # Backend FastAPI (/search mode=bm25|dense|hybrid, /categories, /health)
├── web/
│   └── index.html           # Interfaccia web HTML + JS (filtri categoria/data, highlight, paginazione, fuzzy)
├── eval/
│   ├── pool_candidates.py   # Pooling multi-sistema per costruire il gold set
│   ├── gold.jsonl           # Gold set da 45 query con rilevanza graduata (1/2)
│   ├── evaluate.py          # Valutazione con ranx, sweep BM25, latenza, t-test/Wilcoxon, grafici
│   └── results/             # CSV riepilogativi e grafici (comparison.png)
├── tests/                   # Suite pytest (unit + integrazione ES)
└── data/                    # Dump e file intermedi (esclusi da Git)
```

## Setup rapido

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Avvio Elasticsearch (Docker)

Su Mac con 8 GB di RAM (es. tramite Colima con `--memory 3 --cpu 2`):

```bash
docker-compose up -d
```

Attendi che `http://localhost:9200/_cluster/health` risponda con `"status":"green"` o `"yellow"`.

## Pipeline dati e indicizzazione

```bash
# 1. Download dump in streaming (senza decomprimere)
python -m ingest.download

# 2. Esplorazione statistiche dump
python -m ingest.explore

# 3. Parsing e pulizia HTML -> data/clean.jsonl
python -m ingest.parse

# 4. Creazione indici (news con analyzer italian + news_standard) e bulk indexing
python -m index.build_index --with-standard

# 5. (Opzionale per modalità dense/hybrid) Pre-calcolo embedding E5-small
# Su Mac da 8 GB è consigliato fermare temporaneamente ES durante il calcolo degli embedding:
# docker-compose stop && python -m index.build_embeddings && docker-compose start
python -m index.build_embeddings
```

## Architettura ibrida (BM25 + Dense E5-small + RRF)

Per rispettare il vincolo degli 8 GB di RAM (heap Elasticsearch limitato a 1 GB):
- I vettori L2-normalizzati (`10176 x 384`, `float32`, ~15 MB) di `intfloat/multilingual-e5-small` (con prefissi obbligatori `"passage: "` e `"query: "`) sono pre-calcolati e interrogati in memoria con **NumPy** (`search/hybrid.py`).
- In modalità `hybrid` (`GET /search?mode=hybrid`), il backend fonde i Top-50 di Elasticsearch BM25 e i Top-50 del dense retriever tramite **Reciprocal Rank Fusion** ($k = 60$), recuperando da Elasticsearch gli snippet evidenziati `<mark>`.

### Ottimizzazioni di latenza
- **Top-K in $O(N)$ con `np.argpartition`** (`search/hybrid.py`): selezione dei Top-K candidati senza ordinamento completo della matrice, ordinando solo i $K$ elementi estratti.
- **Cache sull'encoding delle query** (`@lru_cache(maxsize=512)` su `DenseRetriever.encode_query`): paginazione e cambi filtro sulla stessa query evitano il ricalcolo dell'encoder neurale (~0 ms).
- **Warm-up controllato allo startup** (`api/main.py`): il lifespan di FastAPI esegue una query dummy `"test"` se `data/embeddings.npy` esiste e `DISABLE_WARMUP != "1"`, eliminando il cold-start sulla prima ricerca senza rallentare `pytest`/CI.
- **Esecuzione parallela BM25 + Dense** (`api/main.py`): in modalità `hybrid`, Elasticsearch e `DenseRetriever.search` vengono eseguiti in parallelo tramite `ThreadPoolExecutor`, restituendo anche il breakdown `es_ms` e `dense_ms` nella risposta JSON.

## Avvio API + Interfaccia Web

```bash
uvicorn api.main:app --reload --port 8000
```

- Web UI: `http://localhost:8000/`
- Documentazione Swagger: `http://localhost:8000/docs`

## Valutazione ed esperimenti

```bash
# Confronto analyzer, boost titolo, frasi, fuzziness, significatività e sweep BM25
python -m eval.evaluate --bm25-sweep
```

I risultati vengono salvati in `eval/results/` (`experiments_summary.csv`, `significance_tests.csv`, `bm25_sweep.csv`, `error_analysis_by_type.csv`, `comparison.png`).

## Test automatici

```bash
pytest -v --cov=ingest --cov=index --cov=api --cov=eval --cov-report=term-missing
```
