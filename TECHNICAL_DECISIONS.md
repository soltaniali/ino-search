# Technical Decisions & Scaling Report

A concise, honest guide covering how **ino-search** works, what the baseline and improvements are, why LLMs and rerankers were not shipped, how it scales to millions of items, how to reproduce every number, and answers to the assignment's discussion topics.

---

## 1. How the System Works

Each `POST /search` request flows through a single read-only in-memory snapshot built at startup:

### C4 Architecture — Level 2: Container Diagram

`ino-search` is intentionally a single-process service with two local read-only stores (no distributed infrastructure).

```mermaid
flowchart TB
    User["User / Client<br/>[Person]<br/>Sends search queries & filters<br/>(Persian, Finglish, English, mixed)"]

    subgraph Sys["ino-search [Software System]"]
        WebAPI["API & Search Service<br/>[Container: Python 3.12 / FastAPI / Uvicorn]<br/>Validates requests, builds indexes at startup,<br/>executes lexical/semantic/hybrid search & ranking"]
        CatalogStore[("Catalog Snapshot<br/>[Container: Local JSON Files]<br/>data/products.json & data/posts.json")]
        ModelStore[("Embedding Model Files<br/>[Container: Local File Store]<br/>.model/multilingual/ (ONNX + tokenizer)")]
    end

    HF["Hugging Face Hub<br/>[External System]<br/>One-time model download only<br/>(SHA-256 verified)"]

    User -->|"POST /search, GET /health, GET /ready<br/>[HTTP / JSON]"| WebAPI
    WebAPI -->|"Reads & validates at startup<br/>[File I/O]"| CatalogStore
    WebAPI -->|"Loads ONNX weights at startup<br/>[File I/O]"| ModelStore
    ModelStore -.->|"Optional explicit download<br/>(python -m search.model) [HTTPS]"| HF
```

### C4 Architecture — Level 3: Component Diagram (Inside API & Search Service)

Shows only the components inside the **API & Search Service** container and their actual runtime/startup dependencies.

```mermaid
flowchart TB
    Client["User / Client<br/>[Person]"]

    subgraph Service["API & Search Service [Container: FastAPI / Uvicorn]"]
        API["API Layer<br/>[Component: search/api.py]<br/>Routes, Pydantic validation (422),<br/>health/readiness, query-free logging"]
        Engine["Search Orchestrator<br/>[Component: search/engine.py]<br/>Owns request lifecycle, Finglish shortcut,<br/>and BM25 fallback policy"]
        Catalog["Catalog Loader<br/>[Component: search/catalog.py]<br/>Parses JSON, enforces unique IDs,<br/>keeps only verified active links"]
        Model["Model Manager<br/>[Component: search/model.py]<br/>Downloads & SHA-256 checks MiniLM files"]
        Text["Text Normalizer<br/>[Component: search/text.py]<br/>Persian/Arabic folding, digits,<br/>half-spaces, bilingual aliases"]
        Finglish["Finglish Resolver<br/>[Component: search/finglish.py]<br/>Catalog-derived phonetic index"]
        Intent["Intent & Negation Guard<br/>[Component: search/intent.py]<br/>Negations, numeric specs,<br/>unknown modifiers"]
        Retrieval["Retrieval Indexes<br/>[Component: search/retrieval.py]<br/>BM25 index + MiniLM ONNX encoder"]
        Ranking["Ranker & Linker<br/>[Component: search/ranking.py]<br/>compact(), eligible_items(), fuse(),<br/>boost_direct(), propagate(), dedup"]
        Config["Configuration<br/>[Component: search/config.py]<br/>Paths, weights & thresholds"]
    end

    CatalogStore[("Catalog Snapshot<br/>[JSON Files]")]
    ModelStore[("Model Store<br/>[ONNX + Tokenizer]")]

    Client -->|"HTTP / JSON"| API
    API --> Engine
    Engine --> Catalog
    Engine --> Model
    Engine --> Finglish
    Engine --> Intent
    Engine --> Retrieval
    Engine --> Ranking
    Catalog --> Text
    Catalog -->|"Startup load"| CatalogStore
    Model -->|"Verify / load"| ModelStore
    Retrieval --> Text
    Retrieval --> Config
    Ranking --> Text
    Ranking --> Intent
    Ranking --> Config
    Intent --> Text
```

### Per-Request Flow

```mermaid
flowchart LR
    Q["User Query + Filters"] --> F["Pre-filter (eligible_items)"]
    F --> N["Normalize & Finglish (text.py, finglish.py)"]
    N --> I["Intent & Negation Checks (intent.py)"]
    I --> R{"Confident Finglish?"}
    R -- "Yes (lexical_first)" --> B["BM25 only"]
    R -- "No" --> H["BM25 + MiniLM (ONNX CPU)"]
    B --> RK["Fuse, Boost, Link (propagate), Dedup"]
    H --> RK
    RK --> O["Ordered Hits + Signals + Latency"]
```

| Layer | File(s) | Responsibility |
|---|---|---|
| Ingestion & schema | [`search/catalog.py`](search/catalog.py) | Strict Pydantic validation of `products.json` / `posts.json`; drops missing refs (e.g., `s23 → "retired"`) and ignores links on `verified: false` posts (e.g., `s24`). |
| Normalization & Finglish | [`search/text.py`](search/text.py), [`search/finglish.py`](search/finglish.py) | Unifies Persian/Arabic letters, digits, half-spaces, and key bilingual terms; builds a catalog-derived phonetic index for Finglish. |
| Guardrails / Intent | [`search/intent.py`](search/intent.py) | Conservative rules for local negation (`not`, `without`, `بدون`, `فاقد`), unsupported numeric specs, and unknown modifiers beside a category. |
| Retrieval | [`search/retrieval.py`](search/retrieval.py), [`search/model.py`](search/model.py) | Normalized BM25 + local quantized multilingual MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`, ONNX CPU). |
| Ranking & linking | [`search/ranking.py`](search/ranking.py) | Hard pre-filters, 50/50 fusion, field boosts, verified post-to-product score transfer, and startup/result-time deduplication. |
| Serving | [`search/engine.py`](search/engine.py), [`search/api.py`](search/api.py) | FastAPI endpoints (`POST /search`, `GET /health`, `GET /ready`), validation (HTTP 422), and query-free request logging. |
| Settings & evaluation | [`search/config.py`](search/config.py), [`evaluation/`](evaluation/), [`tests/`](tests/) | All thresholds in one file; reproducible evaluation sets, bootstrap CIs, abstention probes, benchmarks, and automated tests. |

---

## 2. Baseline vs. Improvements

The assignment PDF defines lexical search (**BM25**) as the baseline, then semantic and hybrid. However, in modern search engineering, **hybrid retrieval itself is often treated as the real baseline**—so below we separate both clearly:

| Stage | What was built | Why it matters | Main set (80 queries) R@5 / nDCG@10 |
|---|---|---|---:|
| **PDF Baseline (`lexical`)** | Normalized BM25 with max term count across English/Persian views (`k1=1.2`, `b=0.75`). | Fast, deterministic, strong on exact brands, models, and codes; zero model dependency. | 79.0 / 82.5 |
| **Semantic only (`semantic`)** | Local quantized multilingual MiniLM ONNX embeddings (mean-pooled, truncated to 128 tokens, EN+FA views summed and normalized). | Handles paraphrases and cross-lingual queries without exact keyword overlap. | 75.4 / 75.2 |
| **Modern Baseline + Social Ranking (`hybrid`)** | 50/50 BM25 + positive cosine fusion + field boosts (title/category/attributes/content cues). | Balances exact precision with semantic recall. | **84.7 / 90.5** *(full hybrid pipeline)* |

### Meaningful Improvements Built *On Top* of Hybrid

1. **Verified post-to-product linking (`propagate`)**: Transfers `0.70 × post_score / original_link_count` from matching creator posts to their linked products (max, never sum; never from `negative_review`; ignores unverified/retired links; exposes `via_post`). Connects discovery content to purchasable products.
2. **Hard pre-filtering across linked entities (`eligible_items`)**: Evaluates `category`, `max_price`, and `available` *before* scoring. Posts qualify only if at least one trusted linked product passes every active filter.
3. **Multilingual & Finglish retrieval + latency shortcut**: Normalizes Persian/Arabic/digits/half-spaces and builds a catalog-derived phonetic index for Finglish. Confident matches take a BM25-only shortcut (`lexical_first: true`), skipping the encoder on 18/80 main queries.
4. **Abstention & conservative intent guardrails**: Query-level gates (`MIN_LEXICAL=0.20`, `MIN_COSINE=0.60`), negation checks, and unsupported-spec checks cut general false answers from `12/12` (semantic) down to **`1/12`**.
5. **Deduplication & diversity**: Collapses identical offers and ≥85% Jaccard reposts before IDF/vector indexing, and caps repeated product groups at 2 posts per result list.

> **Honest note on extra experiments:** MiniLM rerankers and a multilingual cross-encoder were tested in earlier commits (`4df8b42`, `28f9719`), but intentionally **not** shipped in the default path due to extra CPU latency, added model weight/complexity, and the risk of overfitting on a small synthetic catalog without independent human labels.

> **Honest note on weak splits:** On the 12 filtered queries, semantic alone (`100 / 93.7`) slightly beat hybrid (`95.8 / 91.7`). On the 20 alternate spellings, the 95% bootstrap CI for hybrid vs. lexical nDCG spans `-4.4` to `+7.1` points. All weights and thresholds are hand-tuned on this prototype, not learned.

---

## 3. Why We Did Not Use LLMs (and Where a Small LLM *Would* Help)

The assignment treats LLMs as optional (*"Use it only where it adds clear value"*). We kept the default path LLM-free for this prototype because:

1. **Cost & zero-secret reproducibility:** Local ONNX inference has `$0` API cost, needs no API keys, and runs deterministically offline (or in pure BM25 mode without the model).
2. **Latency budget:** The hybrid CPU path runs in **6.0 ms p50 / 8.8 ms p95** serially (8.9 / 13.3 ms with 4 concurrent clients). Calling a large hosted LLM on every query would dominate latency.
3. **Catalog grounding:** Search must never hallucinate items, prices, stock, or sizes. Retrieval + strict pre-filters guarantee every hit comes from validated catalog records.

### Where a **small LLM** *is* worth adding at scale (low or zero latency impact)

Avoiding LLMs everywhere is **not** the right long-term stance. A small, quantized local LLM (or distilled encoder/parser) can meaningfully improve search quality without blowing up latency when used in the right place:

- **Offline at indexing time (0 ms query latency):** Extract missing structured fields from messy descriptions and captions (`age_group`, `max_laptop_inches`, `waterproof`, normalized brand/category), generate clean bilingual summaries, and flag likely bad post-to-product links for review. This directly fixes our current failures (*adult boots for a child*, *19-inch laptop bag*).
- **Selective online routing (low average latency):** Keep simple/exact/Finglish queries on BM25 + bi-encoder, and invoke a small LLM/query-parser *only* on complex, multi-constraint, or zero-result natural-language queries—with strict JSON schema validation, caching, and deterministic fallback to the hybrid pipeline.

---

## 4. Discussion Topics (From Assignment Page 5)

### A. How would you scale this from a small local catalog to millions of products and posts?

The current prototype holds 42 products and 25 posts (after dedup) in RAM and uses exact scans. It is intentionally **not** a distributed production architecture. At millions of items:

- **Incremental indexing:** Move off full-file JSON reloads to an event-driven pipeline (e.g., Kafka/CDC) that updates only changed products/posts and keeps model/index versions aligned.
- **Lexical + vector storage:** Replace Python dicts and exact NumPy dot products with sharded inverted indexes (OpenSearch/Elasticsearch) and filtered approximate nearest-neighbor (ANN) vector search (e.g., HNSW/IVF with quantization). For reference, 1M 384-d float32 vectors need ~1.43 GiB before index overhead.
- **Deduplication:** Replace `O(n²)` pairwise Jaccard repost checks with indexed text fingerprints (MinHash/SimHash).
- **Finglish phonetic index:** Cap candidate lists and rank alternatives using edit likelihood, corpus frequency, and real query logs.
- **Two-stage retrieval & reranking:** Keep fast BM25 + bi-encoder recall in stage 1, then run a lightweight cross-encoder or learned ranker only on the top *K* candidates (e.g., top 50–100).
- **Fresh commerce data:** Re-check live price and stock from the source of truth before display so cached indexes cannot serve stale offers.

### B. How would you incorporate user behavior (clicks, saves, purchases) without popularity bias or a feedback loop?

- **Separate relevance from popularity:** Treat behavioral features as bounded signals alongside content/metadata relevance, not raw counts that let old winners dominate forever.
- **Debias logged feedback:** Account for position bias (e.g., inverse propensity scoring / randomized top-*K* exploration on a small traffic slice) and expose *new* items/creators fairly.
- **Use higher-intent signals:** Weight saves, verified clicks, and purchases higher than raw impressions or views, and decay stale engagement over time.
- **Cold start fallback:** Keep pure text + metadata + verified-link scoring (the current design) for new products/posts until enough interactions accumulate.
- **Measure fairness & loops:** Track impression share and click-through rate for new sellers/creators and run offline + A/B checks before promoting behavioral weights.

### C. How would you detect and handle stale prices, unavailable products, or posts linked to the wrong product?

- **Stale prices / inventory:** Track `updated_at` timestamps and TTLs per listing; treat missing/expired price or stock as **unknown** (failing strict filters rather than guessing). Re-validate price and availability right before checkout/display.
- **Unavailable products:** Already supported in ranking (`available: true` hard-filters; without a filter, unavailable variants take a `15%` penalty when an in-stock sibling shares the title). Keep out-of-stock items out of post-link qualification when stock filters are active.
- **Wrong or untrusted links:** Only allow `verified: true` links pointing to active catalog IDs (retired targets like `s23` and disputed posts like `s24` are already excluded from propagation). At scale, flag suspicious links by checking **cross-modal/text consistency** between caption and linked product, creator dispute reports, high bounce/return rates, and automated human-in-the-loop review queues.

### D. How would you monitor search quality after launch and decide when to re-index or update embeddings?

- **Online metrics (by language & query type):** Query reformulation rate, zero-result rate, saves/product-opens/CTR at top-*K*, and latency/error SLOs (`GET /ready` for model fallback).
- **Offline regression suite:** Maintain a continuously refreshed golden set with **independent human judgments** (separate from development data) and run Recall@5 / nDCG@10 + hard-negative checks on every change.
- **When to re-index:** Incrementally on product/post writes, price/stock flips, or link-trust changes; full rebuild on normalization/Finglish/schema changes.
- **When to update embeddings:** Only when switching/fine-tuning the encoder, observing vocabulary/domain drift (new brands, slang, rising zero-result or reformulation rates), or after offline/A/B tests show a retrieval-tuned model (e.g., `multilingual-e5-small` with query/passage prefixes and fresh calibration) beats the current index. Always version model + index together and swap atomically.

---

## 5. Why We Did Not Use FAISS (and Dataset Size Trade-off)

With **42 products and 25 posts** (67 vectors of 384 float32s ≈ **100 KB**), a single exact NumPy matrix multiply (`self.matrix @ query` in [`search/retrieval.py`](search/retrieval.py)) is:

- **Exact** (zero ANN recall loss),
- **Sub-millisecond** (virtually all of the ~6 ms is running the ONNX encoder, *not* vector search),
- **Zero extra dependency** (`pyproject.toml` stays tiny and cross-platform on Windows — `faiss-cpu` adds wheel/ABI friction and extra overhead on tiny pre-filtered sets).

The assignment explicitly states *"a local in-memory index **or** FAISS is sufficient."* Using FAISS here would add complexity without fixing any bottleneck.

> **Honest dataset-size caveat:** Even at **1,000–10,000 items** (384 float32s ≈ **1.5–15 MB**), exact NumPy remains sub-millisecond and exact. Still, **67 items is too small** to stress ranking stability, BM25 IDF behavior, phonetic collisions, or latency under realistic load. Adding a **1,000+ item synthetic stress benchmark** is an immediate next step; moving to an ANN index (**FAISS / HNSW / ScaNN / OpenSearch**) becomes necessary at **hundreds of thousands to millions** of vectors.

---

## 6. Known Limitations, Missing Modalities & Failure Modes

### Data Representation & Visual/Multimodal Gap
- **Flat 128-token text representation:** [`Product`](search/catalog.py) and [`Post`](search/catalog.py) concatenate brand, title, category, attributes, and description into one flat string for BM25 and one summed vector for MiniLM, **truncated at 128 tokens** ([`Dense`](search/retrieval.py)). Important late fields can be diluted or dropped, and bilingual view averaging can dilute language-specific evidence.
- **No visual/audio data:** The synthetic JSON datasets contain no image or video fields, so we cannot inspect product photos, video frames, text on screen, or spoken reviews. Real social-commerce items carry major relevance signal in visuals and audio (color, silhouette, fit, item actually in focus).

### Evaluation & Ranking Limitations
Directly from [`evaluation/REPORT.md`](evaluation/REPORT.md):
- **Small synthetic catalog & same-author evaluation:** 42 products and 25 posts (after dedup), with one author creating the catalog, queries, and labels and inspecting failures during development.
- **Hand-tuned weights & rules:** `LEXICAL_WEIGHT=0.5`, `LINK_DISCOUNT=0.70`, `MIN_LEXICAL=0.20`, `MIN_COSINE=0.60`, and `POSTS_PER_LINK_SET=2` are heuristic choices for this small catalog—not learned.
- **Missing structured compatibility fields:** Adult hiking boots can still match a child's request, and a smaller laptop bag can match a 19-inch laptop query.
- **Short/ambiguous Finglish & intent misses:** A Finglish chair query returns a loafer; `kafsh baraye varzesh` abstains; the subway conversation request fails in Persian, English, and Finglish.
- **Link credit approximation:** Multi-product posts split credit equally (`1/N`), even when one item is the hero and another is background.
- **Explainability scope:** `POST /search` now exposes `score_breakdown` (exact per-stage contributions summing to `score`) and product `snippet`s alongside `matched_signals` and `via_post`. Post captions already appear in `title`.

---

## 7. What to Optimize & Replace Next

| Current Gap | What to Replace It With | Expected Benefit |
|---|---|---|
| Flat text-only MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`, 128 tokens) | **Retrieval-tuned multilingual encoder** (e.g., `multilingual-e5-small` / `bge-m3` with query/passage formatting) + separate field encodings (title/brand vs. description) | Higher semantic recall, no silent truncation/dilution of key fields. |
| Missing images & videos | **Multimodal encoders** (**CLIP / SigLIP** for product photos and sampled video keyframes) + **OCR** (on-screen text) + **ASR** (Persian/English speech transcripts from creator videos) | Finds visual attributes (color, cut, style) and spoken product mentions missing from captions. |
| Tiny 67-item synthetic dataset & same-author labels | **1,000+ item synthetic stress catalog** + **independent human-labeled golden set** | Realistic IDF/collision/latency measurement and unbiased evaluation. |
| Exact NumPy scan & full-file startup reloads | **Incremental indexing** (Kafka/CDC) + **OpenSearch/Elasticsearch** + **FAISS / HNSW / ScaNN** filtered ANN (at 100k–millions) | Online updates (no restart for cold-start items) and sub-second latency at scale. |
| `O(n²)` pairwise Jaccard dedup & unmerged unbranded products | **MinHash / SimHash** fingerprints + semantic near-duplicate clustering + better entity resolution | Scales deduplication and catches paraphrased reposts. |
| Hand-tuned weights, `1/N` link credit & brittle `intent.py` rules | **Two-stage retrieval + lightweight cross-encoder / learned ranker (LTR)** trained on independent labels & debiased clicks; **offline small quantized LLM** to extract structured fields (`age_group`, `max_laptop_inches`) and flag bad links | Replaces magic numbers, separates hero vs. background products in posts, and fixes free-text constraint failures with 0 ms added query latency. |
| Static `source` & stale-metadata risks | `updated_at` TTLs + live price/stock re-checks before display + automated link-consistency checks | Prevents stale offers and wrong post-to-product links. |

---

## 8. How to Run, Use, and Reproduce Everything

From `ino-search/` (Python 3.12 + [uv](https://docs.astral.sh/uv/guides/projects/)):

### Setup & Serve
```sh
uv sync --locked
uv run --locked python -m search.model
uv run --locked uvicorn search.api:create_app --factory --host 127.0.0.1 --port 8000
```
- Interactive docs: `http://127.0.0.1:8000/docs`
- Health / readiness: `GET /health` and `GET /ready` (`503` if running in BM25 fallback mode)
- Offline BM25 mode: skip `python -m search.model`; the API still serves `POST /search`.

### Example Query
```sh
curl -sS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"comfortable waterproof shoes for walking","limit":10,"filters":{"category":"shoes","max_price":5000000}}'
```

### Reproduce Tests, Evaluations & Benchmarks
```sh
uv run --locked python -m pytest -q
uv run --locked python -m evaluation.run --output local-results.json
uv run --locked python -m evaluation.run --split check
uv run --locked python -m evaluation.run --split filtered
uv run --locked python -m evaluation.run --split spellings
uv run --locked python -m evaluation.run --split fresh
uv run --locked python -m evaluation.calibrate
uv run --locked python -m evaluation.abstention
uv run --locked python -m evaluation.benchmark --output local-benchmark.json
```

See also: [README.md](README.md) · [DESIGN.md](DESIGN.md) · [evaluation/REPORT.md](evaluation/REPORT.md) · [TECHNICAL_NOTE.pdf](TECHNICAL_NOTE.pdf)
