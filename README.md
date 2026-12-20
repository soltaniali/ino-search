# Search across products and creator posts

A local FastAPI service for an English social-commerce catalog. Try **Bao's upside down laptop spill test**. The first hit is the remembered post. The second is the red travel mug, reached through that post even though its listing never mentions Bao or a laptop.

[Two-page technical note](TECHNICAL_NOTE.pdf) · [Evaluation and benchmarks](evaluation/REPORT.md) · [Design decisions](DESIGN.md) · [Submission note](SUBMISSION.md)

## Run locally

From the extracted `ino-search` directory, use Python 3.12 and [uv](https://docs.astral.sh/uv/guides/projects/). Tested with CPython 3.12.14 and uv 0.12.10 on Windows x64. The lock includes test and measurement tools.

```sh
uv sync --locked
uv run --locked python -m search.model
uv run --locked uvicorn search.api:create_app --factory --host 127.0.0.1 --port 8000
```

Open [the interactive API docs](http://127.0.0.1:8000/docs) and expand **POST /search**. Startup validates both JSON arrays and builds the in-memory indexes. Stop with Ctrl+C. Restart after any catalog or model change.

- The second command downloads the public [MiniLM model and tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) once into `.model/` and checks both SHA-256 digests. Allow roughly 91 MB. No keys, GPU or remote query processing.
- With dependencies installed, skip the download for offline BM25. Missing or corrupt files produce a warning and `"mode":"lexical"`. Rerun the downloader and restart to restore hybrid. A failed runtime initialization with valid files is an error. For a machine without internet, copy both verified files from another installation to `.model/`.
- **Expected warning** about `s23` demonstrates a retired listing. The caption remains searchable. Malformed records or duplicate IDs instead stop startup.

## Search

Send this JSON to `http://127.0.0.1:8000/search` with `Content-Type: application/json`.

```json
{
  "query": "comfortable waterproof shoes for walking",
  "limit": 10,
  "filters": {"category": "shoes", "max_price": 5000000}
}
```

PowerShell example for a creator-led search

```powershell
$body = @{ query = "Bao's upside down laptop spill test"; limit = 2 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/search -Method Post -ContentType application/json -Body $body | ConvertTo-Json -Depth 6
```

POSIX shell example for a purchase-ready search

```sh
curl -sS http://127.0.0.1:8000/search -H 'Content-Type: application/json' -d '{"query":"waterproof shoes","filters":{"category":"shoes","max_price":5000000,"available":true}}'
```

| Input | Meaning |
|---|---|
| `query` | Required string, 1–256 characters after trimming, including a letter or number. English is the intended language. |
| `limit` | Integer 1–50, default 10. |
| `filters` | Optional object. `category` is a normalized exact name, `max_price` is an inclusive nonnegative integer, `available` is a strict boolean. Omitted or null individual constraints are inactive. False requests known unavailable listings. |

Only explicit filters are mandatory. Free text like “under 500” does not enforce a price ceiling. No stock filter means sold-out and unknown-stock items can appear. A post needs **one verified, known product satisfying every active condition**. Only qualifying links are exposed. Unlinked, disputed and orphan posts can appear without filters. A multi-item caption may discuss other products too.

The response preserves `query`, ordered `results` and measured `latency_ms` and adds `mode`. Latency covers filtering through hit construction, excluding HTTP and serialization. Each hit has `id`, `type`, `title` (caption for posts), `score` and `matched_signals`. Products can add brand, category, price, availability, attributes and a winning `via_post`. Posts include creator or seller, source and eligible `product_ids`. Unknown optional fields are omitted. Scores can exceed 1 and have meaning only for ordering this response. Signals include actual evidence and named ranking priors, explained in [DESIGN.md](DESIGN.md).

Invalid requests, including unknown fields, return HTTP 422 with field locations in `detail`. No matches return 200 and an empty array. The engine never relaxes filters to fill the limit. Logs record mode, count and elapsed time without the query text.

## Verify

```sh
uv run --locked python -m pytest -q
uv run --locked python -m evaluation.run --output local-results.json
uv run --locked python -m evaluation.run --split check --output local-check.json
uv run --locked python -m evaluation.run --split dev
uv run --locked python -m evaluation.benchmark --output local-benchmark.json
```

The tests exercise the real encoder when installed and report explicit skips otherwise. The comparison and full benchmark require the verified model. The benchmark binds temporary loopback ports. No running API is needed. The checked-in [results](evaluation/results.json) include per-query ranks. Use the same names under `evaluation/` as output paths only to replace the reference runs.

| Primary set, 20 queries | Recall@5 | nDCG@10 |
|---|---:|---:|
| BM25 | 0.7325 | 0.7800 |
| MiniLM | 0.7442 | 0.8228 |
| Equal-weight fusion | **0.7900** | 0.8435 |
| Hybrid with product fields and post links | 0.7667 | **0.9153** |

Hybrid is the service default because it places high-value results earlier on these judgments. Plain fusion retrieves more of the judged set in five slots. This is a small synthetic comparison. See the [failure cases and additional check](evaluation/REPORT.md) before generalizing.

## Change the catalog

Both UTF-8 files contain JSON arrays. All data, including creator names, examples using brand names, prices and stock, is synthetic. Prices use one shared integer unit with no currency conversion. IDs are nonblank strings unique across both files.

- [products.json](data/products.json) has 43 rows. Require `id` and `title`. Optional `category`, `brand`, `description`, nonnegative integer `price` and boolean `available` can be unknown. `attributes` defaults to an empty string-to-string map. Use strings for sizes and units.
- [posts.json](data/posts.json) has 26 rows. Require `id` and `caption`. Optional `creator` and `seller` are indexed. `source` is a string map shown for provenance. `product_ids` defaults to an empty list. Set `verified` to true only for trusted associations. This is a feed assertion, with no automatic fact checking.

Example challenges include same-name size variants, an accessory named after a headset, a repost, a two-product outfit and a sparse backpack listing. Revisit the separate judgments if the catalog changes.

## Code map

| Path | Responsibility |
|---|---|
| `search/catalog.py`, `config.py` | Strict schemas, snapshot and link validation, paths and ranking parameters |
| `search/model.py`, `retrieval.py` | Explicit model fetch, BM25 postings, CPU embeddings and exact vector search |
| `search/ranking.py` | Eligibility, score fusion, direct evidence, one-hop links and deduplication |
| `search/engine.py`, `api.py` | Timed orchestration, FastAPI lifespan and HTTP contract |
| `evaluation/`, `tests/` | Independent judgments, metrics, experiment runners and regression coverage |
